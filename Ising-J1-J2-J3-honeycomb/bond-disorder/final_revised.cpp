/* COMPILE WITH:
   g++ -fopenmp -O3 -march=native -std=c++17 final_NNIH.cpp -o NNIH

   RUN WITH:
   ./NNIH [int]
*/

//NOTE: must have L even because of cold start with PBC. (odd L won't have the zigzag close in on itself with PBC)

/**************************************************************************************************************************************
 * This program simulates the classical 3D Ising model on the simple hexagonal lattice (honeycomb planes stacked along z, with PBC)
 * with NN, 2NN and 3NN in-plane couplings plus a perpendicular interplane coupling. The Hamiltonian is:
 *
 * H = -\sum_{i,j} J_{i,j} S_i S_j ,  S_i = +/- 1 ,  J_NN = J1, J_2NN = J2, J_3NN = J3, J_perpendicular = Jp.
 *
 * With J1 = +1, J2 = -2, J3 = -2, Jp = +1 the ground state is the 'zigzag' phase (see Wildes et al., PRB 101, 024415 (2020),
 * Fig. 2 and Table II). The zigzag state has three symmetry-related domains. Thus, a three-component order parameter psi is used.
 *
 * It has Z3 x Z2 symmetry (Lattice + Ising spin). It's expected that a quenched bond disorder creates an implectic phase out of the
 * zigzag phase in the clean system. This entails spins forming in a zigzag fashion (3 possible directions) that percolate the
 * lattice ("implexus") as separate clusters and which later break the remaining Z2 spin symmetry. So the Ising symmetry is broken
 * but the lattice symmetry remains unbroken at low temperatures.
 *
 * The transition temperature for the clean model is around (k_B T_c / J_1) = 8.5  (for J_1 = 1, J_2 = J_3 = -2 and J_p = 1)
 *
 * A cold start (random_start = 0 in the input file) prepares a perfect zigzag ground state. The hot start is randomly oriented spins.
 *
 * --------------------------------------|
 * BOND DISORDER (NEMATIC RANDOM FIELDS) |
 * --------------------------------------|
 * Disorder is implemented as a quenched random bond disorder that couples to the nematic order parameter. This is done by adding 
 * the following term to the Hamiltonian: 
 *
 *  \mathcal{H}_{RF} = -\sum_{i, j, S, a} \phi_{a}(i, j, S) \eta_{a}(i, j, S) , 
 *
 *  the sum over i,j,S is over all sites on the honeycomb lattice (S represents the 2 Bravais lattice base sites: A or B) and the
 *  sum over "a" is over the 3 components of \phi and \eta. Here \eta is the local nematic order parameter given by: 
 * (S_{A,B}(i,j) is the Ising spin value at site (i,j) in that honeycomb plane)
 *
 *  \eta_{1}(i, j, A) = S_A(i,j) * (S_B(i-1,j) + S_B(i,j))
 *  \eta_{1}(i, j, B) = S_B(i,j) * (S_A(i,j)   + S_A(i+1,j))
 *  \eta_{2}(i, j, A) = S_A(i,j) * (S_B(i,j-1) + S_B(i,j))
 *  \eta_{2}(i, j, B) = S_B(i,j) * (S_A(i,j)   + S_A(i,j+1))
 *  \eta_{3}(i, j, A) = S_A(i,j) * (S_B(i,j-1) + S_B(i-1,j))
 *  \eta_{3}(i, j, B) = S_B(i,j) * (S_A(i+1,j) + S_A(i,j+1))
 *
 * While the \phi are random variables drawn from a distribution that is symmetric under permutation. The distribution chosen is: 
 *
 * P(\phi_1, \phi_2, \phi_3) = 1/3 * [\delta(\phi_1 - W)*\delta(\phi_2 + W/2)*\delta(\phi_3 + W/2)
 *                                    +\delta(\phi_1 + W/2)*\delta(\phi_2 - W)*\delta(\phi_3 + W/2)
 *                                    +\delta(\phi_1 + W/2)*\delta(\phi_2 + W/2)*\delta(\phi_3 - W)]
 *
 * Basically, if you expand out the random field Hamiltonian by using the above definition of the local nematic order parameter and group 
 * up terms in the original Hamiltonian, you'll find that the result of this disorder is just to change the values of the J1 bonds. This 
 * change essentially weakens one of the J1 bonds and strengthens the other 2 J1 bonds, favoring a certain zigzag direction for that site.
 *
 * To correlate these random nematic fields, first define a kernel size (up to NN distances, up to NNN distances etc.). Then, for each site, 
 * generate 2 independent Gaussian random numbers (mean = 0, variance = 1) which represent the real and imaginary parts of a complex number.
 * Then, go to each site, sum these complex Gaussian numbers over the kernel size centered at that site, divide by the square root of the total 
 * number of sites considered (normalization), calculate the argument of the resulting complex number and choose one of the 3 possible permutations
 * for \phi given above depending on the angle this argument makes (e.g., between 0 and 2\pi/3, choose \phi_1=W, \phi_2=-W/2 and \phi_3=-W/2, if 
 * between 2\pi/3 and 4\pi/3, choose ...).  
 *
 * The goal of correlating the disorder is to give more room for the implectic order to appear.
 *
 *-----------------| 
 * IMPLECTIC ORDER |
 * ----------------|
 * At low temperatures, it's expected that a phase appears that breaks the Z2 Ising spin symmetry, but keeps the Z3 lattice symmetry unbroken.
 * An interwoven ("implexus") network of the 3 possible zigzag ground states percolate the lattice, and each of these percolating clusters 
 * individually breaks the remaining Z2 Ising spin symmetry.
 *
 * -----------------|
 * TEMPERATURE GRID |
 * -----------------|
 * Every system size uses exactly n_rep temperatures on [Ti, Tf] (both ends included, evenly spaced in beta),
 * so all L are simulated at the same temperature points. This is done so that when calculating the disorder 
 * averages, every temperature point has the same number of disorder samples. The beta spacing needed for good
 * swap acceptance shrinks roughly as L^(-3/2) (1.5 = (dimension of system) / 2 , as suggested by Hukushima and Nemoto.),
 * so n_rep has to be chosen for the LARGEST L.
 *
 * Each thread handles length/Nthreads replicas, so length must be a multiple of Nthreads. When the count on
 * [Ti, Tf] is not, the missing replicas are added ABOVE Tf, continuing the same beta spacing, and the points
 * on [Ti, Tf] are left exactly where they were. Those padding temperatures take part in parallel tempering
 * and appear in <o>_pt.dat and <o>_ehist.dat, but <o>.dat only has the rows on [Ti, Tf], so it has the
 * same temperature column for every L and every thread count. 
 *
 * N.B.: In my experience, it's ideal to: not use too many replicas; have around 30% swap acceptance rate; swap often; 
 * extend a considerable amount to the paramagnetic phase to help with equilibration issues at lower temperatures.
 *
 * ----------|
 * SNAPSHOTS |
 * ----------|
 * With snap_every > 0 in the input file, the spin configuration of whichever replica currently sits at
 * the LOWEST temperature is appended to <o>_snap.dat every snap_every parallel tempering rounds.
 *************************************************************************************************************************************/

#include <iostream>   // Input and output
#include <vector>     // Dynamic arrays
#include <array>      // static arrays
#include <cmath>      // exp
#include <fstream>    // Reading and writing to files
#include <string>     // Unique file names
#include <iomanip>    // Set precision of output data
#include <algorithm>  // Std::fill (a little faster than for loop)
#include <cstdint>    // Fixed width integer types (in prng)
#include <cstddef>    // std::size_t
#include <limits>     // numeric_limits (energy histogram range)
#include <memory>     // for std::make_unique
#include <chrono>     // Getting current time
#include <ctime>      // Making time from chrono more human readable
#include <sstream>    // Treats strings as files
#include <omp.h>      // Parallelize
#include <filesystem> // To check if file exists

using RealType = double;
using IntType = long long;

uint64_t master_state[4];

/* xoshiro256+ implementation by David Blackman and Sebastiano Vigna (vigna@acm.org)
 * Public domain.
 *
 * The period of this prng is 2^256 - 1 (roughly 10^77). jump() is being used for each thread
 * at a unique temperature, then long_jump() is used at a certain realization of disorder
 * to guarantee new random numbers.
 */
struct Xoshiro256Plus {
    uint64_t state[4];

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

    // splitmix64 for seeding as recommended by the authors of xoshiro256+
    void seed(uint64_t seed_val) {
        uint64_t z = seed_val;
        for (int i = 0; i < 4; i++) {
            z += 0x9e3779b97f4a7c15;
            uint64_t s = z;
            s = (s ^ (s >> 30)) * 0xbf58476d1ce4e5b9;
            s = (s ^ (s >> 27)) * 0x94d049bb133111eb;
            state[i] = s ^ (s >> 31);
        }
    }

    uint64_t next() {
        const uint64_t result = state[0] + state[3];
        const uint64_t t = state[1] << 17;
        state[2] ^= state[0];
        state[3] ^= state[1];
        state[1] ^= state[2];
        state[0] ^= state[3];
        state[2] ^= t;
        state[3] = rotl(state[3], 45);
        return result;
    }

    double next_double() {
        return (double)(next() >> 11) * 0x1.0p-53;
    }

    // Advances 2^128 steps (roughly 10^38). Used for threads within a temperature range.
    void jump() {
        static const uint64_t JUMP[] = { 0x180ec6d33cfd0aba, 0xd5a61266f0c9392c, 0xa9582618e03fc9aa, 0x39abdc4529b1661c };
        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < 4; i++) {
            for (int b = 0; b < 64; b++) {
                if (JUMP[i] & 1ULL << b) {
                    s0 ^= state[0];
                    s1 ^= state[1];
                    s2 ^= state[2];
                    s3 ^= state[3];
                }
                next();
            }
        }
        state[0] = s0;
        state[1] = s1;
        state[2] = s2;
        state[3] = s3;
    }

    // Advances 2^192 steps (roughly 10^57). Used to move to the next realization of disorder safely.
    void long_jump() {
        static const uint64_t LONG_JUMP[] = { 0x76e15d3efefdcbbf, 0xc5004e441c522fb3, 0x77710069854ee241, 0x39109bb02acbe69d };
        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < 4; i++) {
            for (int b = 0; b < 64; b++) {
                if (LONG_JUMP[i] & 1ULL << b) {
                    s0 ^= state[0];
                    s1 ^= state[1];
                    s2 ^= state[2];
                    s3 ^= state[3];
                }
                next();
            }
        }
        state[0] = s0;
        state[1] = s1;
        state[2] = s2;
        state[3] = s3;
    }

    // 2 Box-Muller generated gaussian numbers of mean 0 and variance 1. 
    void gaussian_pair(double& z1, double& z2) {
        double u1 = next_double();
        do { // In principle, prng can return 0...
            u1 = next_double(); 
        } while (u1 == 0.0); 

        double r  = std::sqrt(-2.0 * std::log(u1));
        double u2 = next_double();
        double th = 6.283185307179586476925 * u2; // const is 2pi
        z1 = r * std::cos(th);
        z2 = r * std::sin(th);
    }
};

inline int fast_mod(int a, int b) {
    int r = a % b;
    return r < 0 ? r + b : r;
}
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/* Honeycomb geometry, expressed as offsets in the triangular Bravais cell indices (i,j).
 * Cell (i,j) holds two basis sites: s = 0 (sublattice A) at i*a1 + j*a2, and s = 1 (sublattice B)
 * at the same point + delta, with a1 = (3/2, sqrt(3)/2), a2 = (3/2, -sqrt(3)/2), delta = (1,0).
 *
 *   1NN : 3 sites at distance a,        on the OPPOSITE sublattice
 *   2NN : 6 sites at distance sqrt(3)a, on the SAME sublattice
 *   3NN : 3 sites at distance 2a,       on the OPPOSITE sublattice
 *
 * The tables below are written for sublattice A. For sublattice B every offset is negated
 * (o2 is inversion symmetric, so it is identical for both).
 *
 *   slot 0 : A(i,j) - B(i-1,j)   frustrated in psi_1  [ psi_1 = sum (-1)^i     (S_A + S_B) ]
 *   slot 1 : A(i,j) - B(i,j-1)   frustrated in psi_2  [ psi_2 = sum (-1)^j     (S_A + S_B) ]
 *   slot 2 : A(i,j) - B(i,j)     frustrated in psi_3  [ psi_3 = sum (-1)^(i+j) (S_A - S_B) ]
 */
inline constexpr int o1[3][2] = { {-1, 0}, { 0,-1}, { 0, 0} };
inline constexpr int o2[6][2] = { { 1, 0}, {-1, 0}, { 0, 1}, { 0,-1}, { 1,-1}, {-1, 1} };
inline constexpr int o3[3][2] = { {-1,-1}, {-1, 1}, { 1,-1} };

// represents an instance of the system being simulated
template <int L>            // template helps compiler further optimize
struct alignas(64) System { // alignas(64) is to have instances of this struct live on separate cache lines to boost in parallel part of code 

    static constexpr int Total = 2*L*L*L; // 2 point Bravais basis, where each point has L^3 sites
    static constexpr int Z = 14; // coordination number

    // size_t instead of int to avoid overflow in some template cases
    static constexpr std::size_t NbSize = std::size_t(Total) * std::size_t(Z);

    // fixed size for exponential tables
    static constexpr int NExpA = 216; // 6^3 
    static constexpr int NExpB = 84;  // 7*4*3

    inline static std::array<int, NbSize> Neighbors{};  // address of every neighbor of every site (shared)
    std::array<int8_t, Total> Status;                   // Ising spin (+1 or -1) on each site (private to each replica)
    inline static std::array<RealType, Z> Jbond{};      // coupling attached to each neighbor slot

    /* Jnn[site*3 + m] is the class of the bond in 1NN slot m at that site, whose
     * coupling is Jval[Jnn[site*3 + m]].
     *
     * Both endpoints of a bond store the same number. In the clean model every Jval entry equals J1;
     * with nematic random fields the entries become bond dependent.
     *
     * N.B.: Neighbors and Jnn are IDENTICAL for every replica (one lattice and one disorder
     * realization per Run()). They are therefore SHARED by all System<L> instances (C++17 inline static),
     * written once before the parallel region and read-only from then on to avoid race conditions.
     *
     * Because of this, init_sys(), set_neighbors() and set_nematic_disorder() must be called on ONE
     * System<L> only, before the replicas are created. Calling them on a replica would silently
     * rewrite the lattice underneath every other replica.
     */
    inline static std::array<uint8_t, std::size_t(Total) * 3> Jnn{};
    inline static std::array<RealType, 3> Jval{};

    inline static std::vector<RealType> ExpA{};
    inline static std::vector<RealType> ExpB{};

    Xoshiro256Plus rng;

    void init_sys(bool random_start, RealType J1, RealType J2, RealType J3, RealType Jp,
                  int zigzag_domain = 0) {
        for (int m = 0;  m < 3;  ++m) // NN 
            Jbond[m] = J1;
        for (int m = 3;  m < 9;  ++m) // second NN 
            Jbond[m] = J2;
        for (int m = 9;  m < 12; ++m) // third NN 
            Jbond[m] = J3;
        for (int m = 12; m < 14; ++m) // up and down neighbors (among planes)
            Jbond[m] = Jp;

        // clean value everywhere so far.
        // (set_nematic_disorder() overwrites this when W > 0)
        std::fill(Jnn.begin(), Jnn.end(), uint8_t(0)); // all NN bonds have integer 0, used to index Jval
        std::fill(Jval.begin(), Jval.end(), J1);       // Jval[0] is J1

        if (!random_start) {
            set_zigzag(zigzag_domain); // cold start: a perfect zigzag ground state
        } else {
            for (int i = 0; i < Total; ++i)
                Status[i] = rng.next_double() < 0.5 ? int8_t(1) : int8_t(-1); // hot start
        }
    }

    /* Fills the lattice with one of the three zigzag ground states.
     * The domain argument selects which of the three symmetry related states is used.
     *
     *   domain 0 : S_A(i,j,k) = S_B(i,j,k) =  (-1)^i        -> psi_1 = 1, the 1NN slot 0 bonds are frustrated
     *   domain 1 : S_A(i,j,k) = S_B(i,j,k) =  (-1)^j        -> psi_2 = 1, the 1NN slot 1 bonds are frustrated
     *   domain 2 : S_A(i,j,k) = -S_B(i,j,k) = (-1)^(i+j)    -> psi_3 = 1, the 1NN slot 2 bonds are frustrated
     *
     * The state is uniform along z, which is what Jp > 0 wants.
     *
     * N.B.: The (-1)^i and (-1)^j patterns only close on themselves if L is even.
     */
    void set_zigzag(int domain) { // domain should be 0, 1 or 2
        for (int k = 0; k < L; ++k) {
            for (int i = 0; i < L; ++i) {
                for (int j = 0; j < L; ++j) {
                    int parity;
                    if (domain == 0)
                        parity = i % 2; // (-1)^i
                    else if (domain == 1)
                        parity = j % 2; // (-1)^j
                    else
                        parity = (i + j) % 2; // (-1)^(i+j)

                    int8_t S_A = parity ? int8_t(-1) : int8_t(1);
                    int8_t S_B = (domain == 2) ? int8_t(-S_A) : S_A;

                    Status[idx(i, j, k, 0)] = S_A;
                    Status[idx(i, j, k, 1)] = S_B;
                }
            }
        }
    }

    /* Maps a lattice site to a positive integer.
     * (i, j) are the triangular Bravais cell indices, k is the layer, s is the sublattice (A=0, B=1).
     * Periodic boundary conditions are applied here.
     */
    static inline int idx(int i, int j, int k, int s) {
        i = fast_mod(i, L);
        j = fast_mod(j, L);
        k = fast_mod(k, L);
        return 2*((k*L + i)*L + j) + s;
    }

    // Builds the neighbor table for the simple hexagonal (stacked honeycomb) lattice with PBC.
    // Neighbors[i*Z + j] = address of jth neighbor of site i.
    // j = 0, 1, 2          -> 1NN
    // j = 3, 4, 5, 6, 7, 8 -> 2NN
    // j = 9, 10, 11        -> 3NN
    // j = 12, 13           -> perp
    void set_neighbors() {
        for (int k = 0; k < L; ++k) { // for each z plane
            for (int i = 0; i < L; ++i) { // for each row in the honeycomb lattice
                for (int j = 0; j < L; ++j) { // for each column in the honeycomb lattice
                    for (int s = 0; s < 2; ++s) { // for each basis point in the triangular Bravais lattice
                        int site = idx(i, j, k, s);
                        int g = s ? -1 : 1; // sublattice B has s=1, so g=1, while A has s=0 and g=-1
                        int* nb = &Neighbors[site*Z];

                        // NN: 3 sites, opposite sublattice (1-s)
                        for (int m = 0; m < 3; ++m)
                            nb[m] = idx(i + g*o1[m][0], j + g*o1[m][1], k, 1 - s);

                        // second NN: 6 sites, same sublattice
                        for (int m = 0; m < 6; ++m)
                            nb[3 + m] = idx(i + o2[m][0], j + o2[m][1], k, s);

                        // third NN: 3 sites, opposite sublattice (1-s)
                        for (int m = 0; m < 3; ++m)
                            nb[9 + m] = idx(i + g*o3[m][0], j + g*o3[m][1], k, 1 - s);

                        // Perpendicular: 2 sites, same sublattice
                        nb[12] = idx(i, j, k + 1, s);
                        nb[13] = idx(i, j, k - 1, s);
                    }
                }
            }
        }
    }
    /* Only used for kernels 4 and 5 (3D correlated disorder).
     * Fills 'list' with the sites of the cluster centred on (i, j, k, s) and returns how many there are.
     * In layer k+dz we keep the in-plane shells up to nmax[|dz|]: 0 = the site in that column, 1 = 1NN, 2 = 2NN, 3 = 3NN
     * (same offsets and same g as in set_neighbors). Order: own layer first, then k+1, k-1, k+2, k-2
     */
    static int get_cluster(int i, int j, int k, int s, const int* nmax, int* list) {
        const int dz_list[5] = {0, 1, -1, 2, -2};
        int g = s ? -1 : 1;
        int n = 0;

        for (int l = 0; l < 5; ++l) {
            int dz = dz_list[l];
            int nm = nmax[std::abs(dz)];
            if (nm < 0) continue; // this layer is not used

            int kk = k + dz;

            list[n++] = idx(i, j, kk, s);
            if (nm >= 1)
                for (int m = 0; m < 3; ++m)
                    list[n++] = idx(i + g*o1[m][0], j + g*o1[m][1], kk, 1 - s);
            if (nm >= 2)
                for (int m = 0; m < 6; ++m)
                    list[n++] = idx(i + o2[m][0], j + o2[m][1], kk, s);
            if (nm >= 3)
                for (int m = 0; m < 3; ++m)
                    list[n++] = idx(i + g*o3[m][0], j + g*o3[m][1], kk, 1 - s);
        }
        return n;
    }

    /* Builds one quenched realization of the nematic random field.
     * must be called AFTER set_neighbors(), and BEFORE the replicas are copied out of this object.
     */
    void set_nematic_disorder(RealType J1, RealType W, int kernel) {
        if (W == 0.0) return; // clean model: Jval already holds J1 everywhere

        std::vector<int8_t> dir(Total); // favored zig-zag direction at every site (0, 1 or 2)

        if (kernel <= 0) {
            // uncorrelated disorder: one independent draw per site
            for (int p = 0; p < Total; ++p)
                dir[p] = int8_t(rng.next_double() * 3.0); // choose one permutation
        }
        else {
            // correlated disorder
            std::vector<RealType> gR(Total), gI(Total);
            std::vector<RealType> hR(Total), hI(Total);

            // Generate one complex Gaussian distributed number per site
            for (int p = 0; p < Total; ++p) {
                RealType z1, z2;
                rng.gaussian_pair(z1, z2);
                gR[p] = z1;
                gI[p] = z2;
            }

            if (kernel <= 3) {
                // Neighbors is laid out contiguously, so the site + everything out to the nth neighbor is just slots 0 ... nslots-1
                int nslots;
                if (kernel == 1)      nslots = 3;  // 1NN
                else if (kernel == 2) nslots = 9;  // 1NN + 2NN
                else                  nslots = 12; // 1NN + 2NN + 3NN

                bool use_perp = (kernel == 1); // use_perp is used because I thought that the correlation was only in plane...
                int nterms = nslots + 1;
                if (use_perp) nterms += 2;
                RealType norm = 1.0 / std::sqrt(RealType(nterms));

                for (int site = 0; site < Total; ++site) {
                    // get complex Gaussian number at that site...
                    const int* nb = &Neighbors[site*Z];
                    RealType sR = gR[site];
                    RealType sI = gI[site];

                    // ...and sum it with neighbors
                    for (int m = 0; m < nslots; ++m) {
                        sR += gR[nb[m]];
                        sI += gI[nb[m]];
                    }

                    if (use_perp) { // get perpendicular neighbors too...
                        sR += gR[nb[12]] + gR[nb[13]];
                        sI += gI[nb[12]] + gI[nb[13]];
                    }

                    // normalize
                    hR[site] = norm * sR;
                    hI[site] = norm * sI;
                }
            }
            else {
                // Kernels 4 (18 sites, R = sqrt(3)a) and 5 (35 sites, R = 2a).
                //  (assume spacing between planes is a)
                //  kernel 4: up to 2NN in plane and up to 1NN in adjacent planes (10 + 2*4 = 18)
                //  kernel 5: up to 3NN in plane, up to 2NN in adjacent planes and sites at NNN in perp directions (13 + 2*10 + 2*1 = 35)
                const int shells4[3] = {2, 1, -1}; // last shell kept for |dz| = 0, 1, 2 (-1 = layer not used)
                const int shells5[3] = {3, 2, 0};
                const int* nmax = (kernel == 4) ? shells4 : shells5;

                int list[64];
                int n = 0;

                // the cluster can't wrap onto itself through the PBC (kernel 5 needs L >= 5)
                bool wraps = false;
                for (int s = 0; s < 2; ++s) {
                    n = get_cluster(0, 0, 0, s, nmax, list);
                    for (int a = 0; a < n; ++a)
                        for (int b = a + 1; b < n; ++b)
                            if (list[a] == list[b]) wraps = true;
                }
                if (wraps)
                    std::cerr << "Warning: L=" << L << " is too small for kernel " << kernel << std::endl;

                RealType norm = 1.0 / std::sqrt(RealType(n));

                for (int k = 0; k < L; ++k) {
                    for (int i = 0; i < L; ++i) {
                        for (int j = 0; j < L; ++j) {
                            for (int s = 0; s < 2; ++s) {
                                n = get_cluster(i, j, k, s, nmax, list);

                                RealType sR = 0.0, sI = 0.0;
                                for (int q = 0; q < n; ++q) {
                                    sR += gR[list[q]];
                                    sI += gI[list[q]];
                                }

                                int site = idx(i, j, k, s);
                                hR[site] = norm * sR;
                                hI[site] = norm * sI;
                            }
                        }
                    }
                }
            }

            /*
             * Now get the argument of the resulting complex number (sum of complex gaussians) and map
             * it to one of the three 120 degree arcs on the unit circle on the complex plane. Each sector
             * corresponds to one chosen permutation.
             * */
            const RealType two_pi = 6.283185307179586476925; // a slice of pi...

            for (int site = 0; site < Total; ++site) {
                RealType th = std::atan2(hI[site], hR[site]);
                if (th < 0.0) // wrap around to unit circle
                    th += two_pi;

                int d = int(th * (3.0 / two_pi)); // get corresponding 120 degree sector
                if (d > 2) // in case of numerical error of floating point numbers
                    d = 2;
                dir[site] = int8_t(d);
            }
        }

        // phi_m at a site: W on the favored slot, -W/2 on the other two
        Jval[0] = J1 + W;        // J1 -> J1 + W + W - W/2 - W/2 
        Jval[1] = J1 - 0.5 * W;  // J1 -> J1 + W - W/2 - W/2 - W/2
        Jval[2] = J1 - 2.0 * W;  // J1 -> J1 - W/2 - W/2 - W/2 - W/2

        // Enumerates every NN bond exactly once.
        for (int k = 0; k < L; ++k) {
            for (int i = 0; i < L; ++i) {
                for (int j = 0; j < L; ++j) {
                    const int siteA = idx(i, j, k, 0);

                    for (int m = 0; m < 3; ++m) {
                        const int siteB = Neighbors[std::size_t(siteA) * Z + m]; // neighbor through NN direction m

                        uint8_t J_bond;
                        if (dir[siteA] == m && dir[siteB] == m)
                            J_bond = 2; // this NN bond becomes J1 - 2W
                        else if (dir[siteA] == m || dir[siteB] == m)
                            J_bond = 1; // J1 - W/2 
                        else
                            J_bond = 0; // J1 + W

                        Jnn[std::size_t(siteA) * 3 + m] = J_bond;
                        Jnn[std::size_t(siteB) * 3 + m] = J_bond;
                    }
                }
            }
        }
    }
////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Local exchange field h_i = sum_j J_ij S_j, summed over all Z neighbors of the site
    inline RealType local_field(int site) const {
        const int* nb = &Neighbors[std::size_t(site) * Z];
        RealType h = 0.0;

        // 1NN (carries the nematic random field)
        for (int nn = 0; nn < 3; ++nn)
            h += Jval[Jnn[std::size_t(site) * 3 + nn]] * RealType(Status[nb[nn]]);

        // 2NN, 3NN and perpendicular
        for (int nn = 3; nn < Z; ++nn)
            h += Jbond[nn] * RealType(Status[nb[nn]]);

        return h;
    }

    //N.B.: beta[k] is the inverse temperature of slot k (Measurements::beta_of)
    static void build_exp_tables(const std::vector<RealType>& beta) {
        const int length = int(beta.size());
        ExpA.assign(std::size_t(length) * NExpA, 0.0); // NN exponential table 
        ExpB.assign(std::size_t(length) * NExpB, 0.0); // 2NN, 3NN and perp exponential table

        for (int k = 0; k < length; ++k) { // for every temperature...
            // Flipping S_i -> -S_i changes the energy by dE = 2 * S_i * h_i. 
            // Have to calculate exp(-\beta dE) = exp(-2\beta * S_i * h_i). 
            // h_i is split into NN (which have disorder) and the rest (2NN, 3NN and perp).
            // The problem is essentially computing all combinations of the product of 2 Ising spins multiplied 
            // by the coupling strength between them...
            const RealType mb2 = -2.0 * beta[std::size_t(k)];

            // remember that: Jval[0] = J1 + W , Jval[1] = J1 - W/2 and Jval[2] = J1 - 2W
            // generates every combination of exp(-2\beta*(x1 + x2 + x3)), where 
            // xi \in {J1+W, J1-W/2, J1-2W, -J1-W, -J1+W/2, -J1+2W}. The first half of these values 
            // are for when S_i*S_i(NN) = +1 and the second half is for when S_i*S_i(NN) = -1 (this is 
            // the product of the spins at site i and one of its NN)
            for (int c2 = 0; c2 < 6; ++c2) {
                for (int c1 = 0; c1 < 6; ++c1) {
                    for (int c0 = 0; c0 < 6; ++c0) {
                        const RealType v = (c0 < 3 ? Jval[c0] : -Jval[c0 - 3])  
                                         + (c1 < 3 ? Jval[c1] : -Jval[c1 - 3])
                                         + (c2 < 3 ? Jval[c2] : -Jval[c2 - 3]);

                        ExpA[std::size_t(k) * NExpA + c0 + 6 * c1 + 36 * c2] = std::exp(mb2 * v);
                    }
                }
            }

            for (int ip = 0; ip < 3; ++ip) {
                for (int i3 = 0; i3 < 4; ++i3) {
                    for (int i2 = 0; i2 < 7; ++i2) {
                        const RealType v = Jbond[3]  * RealType(2 * i2 - 6)  // possible values are {-6, -4, -2, 0, 2, 4, 6} (every site has 6 2NN)
                                                                             // (-6 is when all the 6 2NN point down, -4 is when 5 of them point down and one up, ...)
                                         + Jbond[9]  * RealType(2 * i3 - 3)  // possible values are {-3, -1, 1, 3} (every site has 3 3NN)
                                         + Jbond[12] * RealType(2 * ip - 2); // possible values are {-2, 0, 2} (every site has 2 perpendicular neighbors)
                                                                             // result is every combination of these values

                        ExpB[std::size_t(k) * NExpB + i2 + 7 * (i3 + 4 * ip)] = std::exp(mb2 * v);
                    }
                }
            }
        }
    }

    // One MCS with the Metropolis algorithm
    void MCS_Metropolis(int k_temp) {
        // get pointers to right place in exponential tables to avoid redundant pointer arithmetic later
        const RealType* eA = &ExpA[std::size_t(k_temp) * NExpA];
        const RealType* eB = &ExpB[std::size_t(k_temp) * NExpB];

        // __restrict__ tells the compiler that the memory to which 
        // these pointers point to is ONLY accessed through them.
        // (only while these pointers are in scope)
        //
        // const tells the compiler that the variabe is read only
        //
        // both of these keywords together helps the compiler optimize this code...
        // (with only const, the compiler would still have to assume that the object 
        // pointed at by the pointer could be altered by someone else, but with __restrict__,
        // this isn't the case)
        int8_t*        __restrict__ st    = &Status[0];
        const int*     __restrict__ nbase = &Neighbors[0];
        const uint8_t* __restrict__ jbase = &Jnn[0];

        for (int step = 0; step < Total; ++step) {
            int site = int(rng.next_double() * Total);

            const int*     nb = nbase + std::size_t(site) * Z; // point to correct place in neighbors array.
            const uint8_t* jc = jbase + std::size_t(site) * 3; // point to correct place in Jnn array.
            const int      Si = int(st[site]);

            // jc[0], jc[1] and jc[2] get the number corresponding to the type of NN bond site i has with its 3 NN.
            // this number can be 0, 1 or 2, which correspond to the bonds J1+W, J1-W/2 and J1-2W. The numbers 0,1,2 are 
            // used to index Jval[] to get the actual values of these bonds. Because of the way the exponential matrices 
            // were constructed, if Si and its NN are aligned, then the value of their bond isn't changed, since the 
            // Boltzmann exponential is exp(-2\beta*(Si*Si(NN)*J1' + ...)), so if Si*Si(NN) = 1, then the contribution 
            // is just J1' which is J1+W, or J1-W/2, or J1-2W. However, if Si*Si(NN) = -1, then the contribution in the 
            // exponential is -J1', which is -J1-W, or -J1+W/2, or -J1+2W, which are values stored in the escond half of the 
            // columns in the exponential table ExpA[], hence why 3 is added below to jc[:] (to go to the second half)
            const int c0 = int(jc[0]) + (Si * int(st[nb[0]]) > 0 ? 0 : 3);
            const int c1 = int(jc[1]) + (Si * int(st[nb[1]]) > 0 ? 0 : 3);
            const int c2 = int(jc[2]) + (Si * int(st[nb[2]]) > 0 ? 0 : 3);

            // get sum of the 6 NNN sites 
            int r2 = 0;
            for (int nnn = 3; nnn < 9; ++nnn)
                r2 += int(st[nb[nnn]]);

            // get sum of 3 NNNN sites
            int r3 = 0;
            for (int nnnn = 9; nnnn < 12; ++nnnn)
                r3 += int(st[nb[nnnn]]);

            // sum of 2 perpendicular sites
            const int rp = int(st[nb[12]]) + int(st[nb[13]]);

            // c.f. build_exp_tables()
            const RealType w = eA[c0 + 6 * c1 + 36 * c2]
                             * eB[((Si * r2 + 6) >> 1) + 7 * (((Si * r3 + 3) >> 1) + 4 * ((Si * rp + 2) >> 1))]; // x >> 1 divides x by 2, granted it's an integer greater than zero.
                                                                                                                 // (which is always the case here since we add the offsets 6, 3 and 2)
            if (w > 1.0 || rng.next_double() < w) { // flip
                st[site] = int8_t(-st[site]);
            }
        }
    }
};

struct Measurements {
    int mcs, pt_mcs, burnin, lag, length, Nthreads;
    int n_rep;               // temperatures on [Ti, Tf], both ends included: the same for every L
    int n_pad;               // extra temperatures ABOVE Tf, only there to make length a multiple of Nthreads
    RealType Bi, Bf, dB, dB_pad, current_beta; // inverse temperatures 
    RealType E1, m2_cs, m4_cs; // energy and magnetizations 
    RealType O2_cs, O4_cs;   // primary order parameter (psi)
    RealType psi_norm_cs;    // |psi| = sqrt(psi_1^2 + psi_2^2 + psi_3^2), configuration by configuration
    RealType psi_abs_cs[3];  // |psi_1|, |psi_2|, |psi_3|
    RealType psi_prod_cs;    // |psi_1 * psi_2 * psi_3|
    RealType eta_cs[3];      // the three components of the local nematic order parameter
    RealType Nl2_cs, Nl4_cs; // local (bond-energy) nematic order parameter
    RealType Ng2_cs, Ng4_cs; // global nematic order parameter, built from psi_m^2
    RealType Nl_abs_cs;      // |Nl|, configuration by configuration
    RealType Ng_abs_cs;      // |Ng|, configuration by configuration

    // maps integer k to inverse temperature beta
    RealType beta_of(int k) const {
        return (k >= n_pad) ? Bf + dB * RealType(k - n_pad) : Bf - dB_pad * RealType(n_pad - k);
    }

    void init_meas(int mcs_in, int pt_mcs_in, int burnin_in, int lag_in,
                   RealType Ti_in, RealType Tf_in, int n_rep_in) {
        Nthreads = omp_get_max_threads();
        mcs      = mcs_in;
        pt_mcs   = pt_mcs_in;
        burnin   = burnin_in;
        lag      = lag_in;

        n_rep    = n_rep_in;  // main() guarantees n_rep >= 2

        n_pad  = (Nthreads - n_rep % Nthreads) % Nthreads;
        length = n_rep + n_pad;

        Bi = 1.0 / Ti_in;                  // Ti_in is the LOW temperature end -> LARGEST beta
        Bf = 1.0 / Tf_in;                  // Tf_in is the HIGH  temperature end -> SMALLEST  beta
        dB = (Bi - Bf) / static_cast<RealType>(n_rep - 1);
        // temperature slot k has beta = Bf + dB*k, so slot 0 is the hottest and slot length-1 the coldest
        // (with padding above Tf the interval starts at slot n_pad instead: slot k has beta_of(k), see above)

        dB_pad = dB;
        if (n_pad > 0 && dB_pad > Bf / RealType(n_pad + 1))
            dB_pad = Bf / RealType(n_pad + 1);
    }
};

/* Gathers relevant observables.
 *
 * Order parameter components:
 *   psi_1 = (1/N) sum (-1)^i     (S_A + S_B)
 *   psi_2 = (1/N) sum (-1)^j     (S_A + S_B)
 *   psi_3 = (1/N) sum (-1)^(i+j) (S_A - S_B)
 *
 * O^2 = psi_1^2 + psi_2^2 + psi_3^2 equals 1 in any perfect zig-zag ground state.
 *
 * Nematic order parameters: n = n_1 + n_2 * e^(2i pi/3) + n_3 * e^(4i pi/3) .
 * Explicitly, Re(n) = n_1 - n_2/2 - n_3/2 and Im(n) = (sqrt3/2)(n_2 - n_3). 
 *
 * local nematic order parameter Nl: n_m = (1/N) sum_site eta_m(site).
 *
 * global nematic order parameter Ng: n_m = psi_m^2. 
 */
template <int L>
void Get(const System<L>& sys, Measurements& meas) {
    RealType m = 0.0, E1 = 0.0;
    RealType psi1 = 0.0, psi2 = 0.0, psi3 = 0.0;
    RealType eta1 = 0.0, eta2 = 0.0, eta3 = 0.0;

    // first get magnetization, energy and the local nematic operator
    for (int site = 0; site < sys.Total; ++site) {
        RealType S_i = RealType(sys.Status[site]);
        m           += S_i;

        // Exchange energy. Every bond is visited twice across the site loop, hence the factor 1/2.
        E1 -= 0.5 * S_i * sys.local_field(site);

        // get the three 1 NN
        const int* nb = &sys.Neighbors[std::size_t(site) * System<L>::Z];
        RealType S_0  = RealType(sys.Status[nb[0]]);
        RealType S_1  = RealType(sys.Status[nb[1]]);
        RealType S_2  = RealType(sys.Status[nb[2]]);

        eta1 += S_i * (S_1 + S_2);
        eta2 += S_i * (S_0 + S_2);
        eta3 += S_i * (S_0 + S_1);
    }

    // now get order parameters
    for (int k = 0; k < L; ++k) { // for every layer... 
        for (int i = 0; i < L; ++i) { // for every row... 
            for (int j = 0; j < L; ++j) { // for every column...
                RealType S_A = RealType(sys.Status[System<L>::idx(i, j, k, 0)]);
                RealType S_B = RealType(sys.Status[System<L>::idx(i, j, k, 1)]);

                RealType ei  = (i % 2) ? -1.0 : 1.0;
                RealType ej  = (j % 2) ? -1.0 : 1.0;

                psi1 += ei * (S_A + S_B);
                psi2 += ej * (S_A + S_B);
                psi3 += ei * ej * (S_A - S_B);
            }
        }
    }

    RealType one_over_Total = 1.0 / RealType(sys.Total);
    m    *= one_over_Total;
    psi1 *= one_over_Total;
    psi2 *= one_over_Total;
    psi3 *= one_over_Total;
    eta1 *= one_over_Total;
    eta2 *= one_over_Total;
    eta3 *= one_over_Total;

    meas.E1    = E1 * one_over_Total;
    meas.m2_cs = m * m;
    meas.m4_cs = meas.m2_cs * meas.m2_cs;

    meas.psi_abs_cs[0] = std::fabs(psi1);
    meas.psi_abs_cs[1] = std::fabs(psi2);
    meas.psi_abs_cs[2] = std::fabs(psi3);

    meas.psi_prod_cs = std::fabs(psi1 * psi2 * psi3);

    RealType p1 = psi1 * psi1, p2 = psi2 * psi2, p3 = psi3 * psi3;

    meas.O2_cs = p1 + p2 + p3;
    meas.O4_cs = meas.O2_cs * meas.O2_cs;

    meas.psi_norm_cs = std::sqrt(meas.O2_cs);

    constexpr RealType half_sqrt3 = 0.86602540378443864676;

    /* Local nematic order parameter. The components are kept with a factor 1/2, so that
     * n_m = (1/2N) sum_site eta_m(site) lies in [-1, 1] and Nl is exactly
     *     Re(Nl) = n_1 - n_2/2 - n_3/2 ,   Im(Nl) = (sqrt3/2)(n_2 - n_3)
     */
    meas.eta_cs[0] = 0.5 * eta1;
    meas.eta_cs[1] = 0.5 * eta2;
    meas.eta_cs[2] = 0.5 * eta3;

    RealType Nl_re = meas.eta_cs[0] - 0.5 * (meas.eta_cs[1] + meas.eta_cs[2]);
    RealType Nl_im = half_sqrt3 * (meas.eta_cs[1] - meas.eta_cs[2]);
    meas.Nl2_cs    = Nl_re * Nl_re + Nl_im * Nl_im;
    meas.Nl4_cs    = meas.Nl2_cs * meas.Nl2_cs;

    RealType Ng_re = p1 - 0.5 * p2 - 0.5 * p3;
    RealType Ng_im = half_sqrt3 * (p2 - p3);
    meas.Ng2_cs    = Ng_re * Ng_re + Ng_im * Ng_im;
    meas.Ng4_cs    = meas.Ng2_cs * meas.Ng2_cs;

    // For susceptibilities
    meas.Nl_abs_cs = std::sqrt(meas.Nl2_cs);
    meas.Ng_abs_cs = std::sqrt(meas.Ng2_cs);
}

// Runs a simulation for a single fixed size (L).
template <int L>
void Run(int mcs_in, int pt_mcs_in, int burnin_in, int lag_in, RealType Ti_in, RealType Tf_in,
         RealType J1, RealType J2, RealType J3, RealType Jp, RealType W, int kernel,
         int n_rep, int n_ebins, int snap_every, bool random_start, std::string output_file_name) {

    // System<L> is normally too large to sit on the stack, so allocate it to the heap
    // (the stack is about 8 Mb. Check with ulimit -s)
    auto sys_ptr = std::make_unique<System<L>>();
    System<L>& sys = *sys_ptr;
    Measurements meas;

    std::vector<System<L>> systems;
    std::vector<Measurements> measurements;
    std::vector<int> map;  // key: replica ID, value: temperature ID
    std::vector<int> tmap; // key: temperature ID, value: replica ID

    std::vector<RealType> Results;

    for (int i = 0; i < 4; ++i)
        sys.rng.state[i] = master_state[i];

    meas.init_meas(mcs_in, pt_mcs_in, burnin_in, lag_in, Ti_in, Tf_in, n_rep);

    const int length   = meas.length;     // number of replicas (n_rep + n_pad)
    const int Nthreads = meas.Nthreads;
    const int Total    = System<L>::Total; // number of spins

    // some diagnostics to keep track of execution in cluster
    std::cout << "L=" << L << "  temperatures: " << meas.n_rep << " on [" << Ti_in << ", " << Tf_in << "]";
    if (meas.n_pad > 0)
        std::cout << " + " << meas.n_pad << " above Tf (hottest T=" << 1.0 / meas.beta_of(0) << ")";
    std::cout << " = " << length << " replicas on " << Nthreads << " threads" << std::endl;

    sys.init_sys(random_start, J1, J2, J3, Jp);
    sys.set_neighbors();

    // a single disorder realization is drawn and copied to every replica below (through the exp table).
    // Different disorder realizations come from different int_param (calls long_jump() int_param times).
    sys.set_nematic_disorder(J1, W, kernel);

    std::vector<RealType> slot_beta(length);
    for (int k = 0; k < length; ++k)
        slot_beta[k] = meas.beta_of(k);
    System<L>::build_exp_tables(slot_beta);

    // Push the master stream past the block just consumed by the disorder, so the thermal streams created
    // below cannot overlap with it.
    if (W != 0.0) {
        sys.rng.jump();
        for (int i = 0; i < 4; ++i)
            master_state[i] = sys.rng.state[i];
    }

    // For checking neighbor vector manually to see if honeycomb is correct
    // for (size_t i = 0; i < sys.NbSize; ++i) {
    //     if (fast_mod(i,sys.Z) == 0) { // new site
    //         std::cout << "---------------------------------------------" << std::endl;
    //         std::cout << "Neighbors of site = " << i/sys.Z << " are:\n";
    //     }
    //     std::cout << sys.Neighbors[i] << " ";
    // }

    systems.assign(length, sys);
    measurements.assign(length, meas);
    map.assign(length, 0);
    tmap.assign(length, 0);

    // 0:m2, 1:m4, 2:E, 3:E^2, 4:O^2, 5:O^4, 6:Nl^2, 7:Nl^4, 8:Ng^2, 9:Ng^4, 10:|psi_1|, 11:|psi_2|,
    // 12:|psi_3|, 13:|psi_1 psi_2 psi_3|, 14:eta_1, 15:eta_2, 16:eta_3, 17:|psi|, 18:|Nl|, 19:|Ng|.
    Results.assign(20 * length, 0.0);

    // the other output files have the same name as the main one: NNIH_<int>_pt.dat, NNIH_<int>_ehist.dat and NNIH_<int>_snap.dat
    std::string base_name = output_file_name;
    if (base_name.size() > 4 && base_name.substr(base_name.size() - 4) == ".dat")
        base_name = base_name.substr(0, base_name.size() - 4); // take out the ".dat"

    // (parallel tempering diagnostics)
    // swap_try[k] and swap_ok[k] count the tried and accepted swaps between temperatures k and k+1.
    // flow[replica] is +1 if that replica was last at the cold end and -1 if it was last at the hot end,
    // so a round trip is when a replica gets to the cold end after having been at the hot end.
    //
    // Note that high pairwise acceptance is necessary but not sufficient, since a single bottleneck
    // stops replicas traversing the chain...
    std::vector<IntType> swap_try(length - 1, 0), swap_ok(length - 1, 0);
    std::vector<int8_t> flow(length, 0);
    IntType round_trips = 0;

    // (total-energy histograms, one per temperature)
    // with disorder, the energy is continuous, so the range of the bins is found in one pass right after the
    // burn in and then padded a bit. Samples that still fall outside are counted apart (underflow and overflow).
    int nbins = n_ebins;
    if (nbins < 0)
        nbins = 0;

    std::vector<IntType> ehist, ehist_under, ehist_over;
    if (nbins > 0) {
        ehist.assign(length * nbins, 0);
        ehist_under.assign(length, 0);
        ehist_over.assign(length, 0);
    }
    RealType e_lo = 0.0, e_hi = 0.0, inv_bin = 0.0;

    // (spin configuration snapshots)
    // Every snap_every parallel tempering rounds, the configuration of the replica that is at the coldest
    // temperature at that moment is appended to <o>_snap.dat (after it's thermalized).
    int snap_period = snap_every;
    if (snap_period < 0)
        snap_period = 0;
    std::string snap_file = base_name + "_snap.dat";

    // make sure each replica generates different random numbers
    for (int i = 0; i < length; ++i) {
        for (int temp = 0; temp < 4; ++temp)
            systems[i].rng.state[temp] = master_state[temp];

        systems[i].rng.jump();
        // master state is always the deepest state in the prng sequence
        for (int j = 0; j < 4; ++j)
            master_state[j] = systems[i].rng.state[j];

        map[i]  = i;
        tmap[i] = i;
        measurements[i].current_beta = measurements[i].beta_of(i);
    }

    // if a hot start was chosen, set each replica to a different hot start. 
    // (for cold start this doesn't apply because every replica will start off with the same ordered configuration)
    if (random_start) {
        for (int i = 0; i < length; ++i)
            for (int site = 0; site < Total; ++site)
                systems[i].Status[site] = systems[i].rng.next_double() < 0.5 ? int8_t(-1) : int8_t(1);
    }

    #pragma omp parallel
    {
        int tid = omp_get_thread_num();
        int my_replicas = length / Nthreads; // how many replicas each thread takes care of

        // Equilibrate ALL replicas with parallel tempering
        int burnin_total = burnin_in + (pt_mcs_in - burnin_in%pt_mcs_in)%pt_mcs_in;
        for (int i = 0; i < burnin_total / pt_mcs_in; ++i) {
            for (int pt_step = 0; pt_step < pt_mcs_in; ++pt_step) {
                for (int j = 0; j < my_replicas; ++j) {
                    int idx = tid + j * Nthreads;
                    for (int k = 0; k < lag_in; ++k)
                        systems[idx].MCS_Metropolis(map[idx]); // one MCS
                }
            }

            for (int j = 0; j < my_replicas; ++j) {
                int idx = tid + j * Nthreads;
                Get(systems[idx], measurements[idx]); // collect observables
            }

            // start proposing swaps
            #pragma omp barrier

            #pragma omp for schedule(static,1)
            for (int k = 0; k < length - 1; k += 2) { // propose swaps for all even replicas
                int a = tmap[k];     // replica at temperature k
                int b = tmap[k + 1]; // replica at temperature k+1

                RealType Delta_E  = (measurements[b].E1 - measurements[a].E1) * Total; // E1 is energy per site
                RealType Delta_B  = measurements[b].current_beta - measurements[a].current_beta;
                RealType exponent = Delta_B * Delta_E;

                if (exponent >= 0.0 || systems[a].rng.next_double() < std::exp(exponent)) { // swap
                    RealType temp = measurements[a].current_beta;
                    measurements[a].current_beta = measurements[b].current_beta;
                    measurements[b].current_beta = temp;

                    tmap[k]     = b;
                    tmap[k + 1] = a;
                    map[b] = k;
                    map[a] = k + 1;
                }
            }

            #pragma omp for schedule(static,1)
            for (int k = 1; k < length - 1; k += 2) { // propose swaps for all odd replicas
                int a = tmap[k];
                int b = tmap[k + 1];

                RealType Delta_E  = (measurements[b].E1 - measurements[a].E1) * Total;
                RealType Delta_B  = measurements[b].current_beta - measurements[a].current_beta;
                RealType exponent = Delta_B * Delta_E;

                if (exponent >= 0.0 || systems[a].rng.next_double() < std::exp(exponent)) { // swap
                    RealType temp = measurements[a].current_beta;
                    measurements[a].current_beta = measurements[b].current_beta;
                    measurements[b].current_beta = temp;

                    tmap[k]     = b;
                    tmap[k + 1] = a;
                    map[b] = k;
                    map[a] = k + 1;
                }
            }
        } // end of burn in phase

        // get the range of the total energy right after the burn in, so the histogram bins
        // cover what is actually sampled and not the (much wider) theoretical range
        if (nbins > 0) {
            #pragma omp for schedule(static,1)
            for (int i = 0; i < length; ++i)
                Get(systems[i], measurements[i]); // update the energy of every replica

            // the omp for above ends with a barrier, so every energy is ready here
            #pragma omp single
            {
                // lowest and highest total energy among all replicas
                RealType e_min = measurements[0].E1 * Total;
                RealType e_max = e_min;
                for (int i = 1; i < length; ++i) {
                    RealType e = measurements[i].E1 * Total;
                    if (e < e_min)
                        e_min = e;
                    if (e > e_max)
                        e_max = e;
                }

                RealType span = e_max - e_min;
                if (span <= 0.0) // all replicas had the same energy
                    span = 1.0;
                e_lo = e_min - 0.20 * span; // room for drift and fluctuation beyond burn-in
                e_hi = e_max + 0.20 * span;
                inv_bin = RealType(nbins) / (e_hi - e_lo);
            }
        }

        // make total_mcs a multiple of pt_mcs
        int total_mcs = mcs_in + (pt_mcs_in - mcs_in%pt_mcs_in)%pt_mcs_in;
        for (int i = 0; i < total_mcs / pt_mcs_in; ++i) {
            for (int pt_step = 0; pt_step < pt_mcs_in; ++pt_step) {
                // evolve each replica at its own (unique) temperature and accumulate its observables in the correct temperature 
                // slot in Results[] to get thermal average.
                for (int j = 0; j < my_replicas; ++j) {
                    int idx = tid + j * Nthreads;

                    for (int l = 0; l < lag_in; ++l)
                        systems[idx].MCS_Metropolis(map[idx]);
                    Get(systems[idx], measurements[idx]);

                    int k_temp = map[idx]; // temperature of this replica
                    const Measurements& mi = measurements[idx];

                    Results[0*length + k_temp] += mi.m2_cs;
                    Results[1*length + k_temp] += mi.m4_cs;
                    Results[2*length + k_temp] += mi.E1;
                    Results[3*length + k_temp] += mi.E1 * mi.E1;
                    Results[4*length + k_temp] += mi.O2_cs;
                    Results[5*length + k_temp] += mi.O4_cs;
                    Results[6*length + k_temp] += mi.Nl2_cs;
                    Results[7*length + k_temp] += mi.Nl4_cs;
                    Results[8*length + k_temp] += mi.Ng2_cs;
                    Results[9*length + k_temp] += mi.Ng4_cs;

                    Results[10*length + k_temp] += mi.psi_abs_cs[0];
                    Results[11*length + k_temp] += mi.psi_abs_cs[1];
                    Results[12*length + k_temp] += mi.psi_abs_cs[2];

                    Results[13*length + k_temp] += mi.psi_prod_cs;

                    Results[14*length + k_temp] += mi.eta_cs[0];
                    Results[15*length + k_temp] += mi.eta_cs[1];
                    Results[16*length + k_temp] += mi.eta_cs[2];

                    Results[17*length + k_temp] += mi.psi_norm_cs;

                    Results[18*length + k_temp] += mi.Nl_abs_cs;
                    Results[19*length + k_temp] += mi.Ng_abs_cs;

                    if (nbins > 0) {
                        RealType e = mi.E1 * Total;
                        int b = int(std::floor((e - e_lo) * inv_bin)); // which bin this energy falls in
                        if (b < 0)
                            ehist_under[k_temp]++;
                        else if (b >= nbins)
                            ehist_over[k_temp]++;
                        else
                            ehist[k_temp * nbins + b]++;
                    }
                }
            }

            // Every replica's energy must be in place before the swaps read it
            #pragma omp barrier

            // Parallel tempering swaps
            #pragma omp for schedule(static,1)
            for (int k = 0; k < length - 1; k += 2) {
                int a = tmap[k];
                int b = tmap[k + 1];

                RealType Delta_E  = (measurements[b].E1 - measurements[a].E1) * Total;
                RealType Delta_B  = measurements[b].current_beta - measurements[a].current_beta;
                RealType exponent = Delta_B * Delta_E;

                swap_try[k]++;

                if (exponent >= 0.0 || systems[a].rng.next_double() < std::exp(exponent)) {
                    swap_ok[k]++;

                    RealType temp = measurements[a].current_beta;
                    measurements[a].current_beta = measurements[b].current_beta;
                    measurements[b].current_beta = temp;

                    tmap[k]     = b;
                    tmap[k + 1] = a;
                    map[b] = k;
                    map[a] = k + 1;
                }
            }

            #pragma omp for schedule(static,1)
            for (int k = 1; k < length - 1; k += 2) {
                int a = tmap[k];
                int b = tmap[k + 1];

                RealType Delta_E  = (measurements[b].E1 - measurements[a].E1) * Total;
                RealType Delta_B  = measurements[b].current_beta - measurements[a].current_beta;
                RealType exponent = Delta_B * Delta_E;

                swap_try[k]++;

                if (exponent >= 0.0 || systems[a].rng.next_double() < std::exp(exponent)) {
                    swap_ok[k]++;

                    RealType temp = measurements[a].current_beta;
                    measurements[a].current_beta = measurements[b].current_beta;
                    measurements[b].current_beta = temp;

                    tmap[k]     = b;
                    tmap[k + 1] = a;
                    map[b] = k;
                    map[a] = k + 1;
                }
            }
            // implicit barrier
            
            // count round trips
            // slot 0 is the hot end and slot length-1 is the cold end
            #pragma omp single
            {
                int hot  = tmap[0];          // replica at the highest temperature
                int cold = tmap[length - 1]; // replica at the lowest temperature

                if (flow[cold] == -1) // it came all the way from the hot end
                    round_trips++;
                flow[cold] = +1;
                flow[hot]  = -1;

                // snapshot of the replica that is at the lowest temperature right now
                if (snap_period > 0 && (i + 1) % snap_period == 0) {
                    const Measurements& mc = measurements[cold];
                    const System<L>& sc = systems[cold];

                    std::ofstream snap(snap_file, std::ios::app);
                    snap << "# snapshot L=" << L
                         << " round=" << (i + 1)
                         << " mcs=" << IntType(i + 1) * pt_mcs_in * lag_in
                         << " T=" << std::setprecision(10) << 1.0 / mc.current_beta
                         << " replica=" << cold
                         << " E=" << mc.E1
                         << " O2=" << mc.O2_cs
                         << " psi_abs=" << mc.psi_abs_cs[0] << "," << mc.psi_abs_cs[1] << "," << mc.psi_abs_cs[2]
                         << std::setprecision(6) << "\n";
                    snap << "# " << L * L << " lines of " << 2 * L << " characters: line k*L+i,"
                            " column 2*j+s is the spin of cell (i,j) in layer k on sublattice s"
                            " ('+' up, '-' down), i.e. site index 2*((k*L+i)*L+j)+s\n";

                    // one line for each (layer, row)
                    for (int layer = 0; layer < L; ++layer) {
                        for (int row = 0; row < L; ++row) {
                            for (int col = 0; col < L; ++col) {
                                for (int s = 0; s < 2; ++s) {
                                    if (sc.Status[System<L>::idx(row, col, layer, s)] > 0)
                                        snap << '+';
                                    else
                                        snap << '-';
                                }
                            }
                            snap << "\n";
                        }
                    }
                    snap << "\n";
                }
            }
        }

        #pragma omp single
        {
            RealType norm = 1.0 / RealType(total_mcs);
            // RealType U_O, U_sg, Cv;

            // only the n_rep temperatures on [Ti, Tf] are written, so this file has the same rows for every L and any number
            // of threads (the padding temperatures above Tf are still simulated and show up in <o>_pt.dat and <o>_ehist.dat)
            std::ofstream out_append(output_file_name, std::ios::app);
            out_append << std::scientific << std::setprecision(12);

            for (int k = meas.n_pad; k < length; ++k) {
                RealType m2 = Results[0*length + k] * norm;
                RealType m4 = Results[1*length + k] * norm;
                RealType e1 = Results[2*length + k] * norm;
                RealType e2 = Results[3*length + k] * norm;
                RealType O2 = Results[4*length + k] * norm;
                RealType O4 = Results[5*length + k] * norm;

                RealType Nl2 = Results[6*length + k] * norm;
                RealType Nl4 = Results[7*length + k] * norm;
                RealType Ng2 = Results[8*length + k] * norm;
                RealType Ng4 = Results[9*length + k] * norm;

                RealType psi1_abs = Results[10*length + k] * norm;
                RealType psi2_abs = Results[11*length + k] * norm;
                RealType psi3_abs = Results[12*length + k] * norm;

                RealType psi_prod = Results[13*length + k] * norm;

                RealType eta1_av = Results[14*length + k] * norm;
                RealType eta2_av = Results[15*length + k] * norm;
                RealType eta3_av = Results[16*length + k] * norm;

                RealType psi_norm = Results[17*length + k] * norm;

                RealType Nl_abs = Results[18*length + k] * norm;
                RealType Ng_abs = Results[19*length + k] * norm;

                RealType beta = measurements[tmap[k]].current_beta;

                out_append << L << " "
                           << 1.0 / beta << " "
                           << m2 << " " << m4 << " "
                           << e1 << " " << e2 << " "
                           << O2 << " " << O4 << " "
                           << Nl2 << " " << Nl4 << " "
                           << Ng2 << " " << Ng4 << " "
                           << psi1_abs << " " << psi2_abs << " " << psi3_abs << " "
                           << psi_prod << " "
                           << eta1_av << " " << eta2_av << " " << eta3_av << " "
                           << psi_norm << " "
                           << Nl_abs << " " << Ng_abs << "\n";
            }
            out_append.close();

            // parallel tempering report, written to <o>_pt.dat (one block per L) and summarized on stdout
            std::ofstream pt_out(base_name + "_pt.dat", std::ios::app);
            pt_out << "# L=" << L << " temperatures=" << length
                   << " n_rep=" << meas.n_rep << " padding=" << meas.n_pad;
            if (meas.n_pad > 0)
                pt_out << " (slots 0.." << meas.n_pad - 1 << " are above Tf)";
            pt_out << " pt_mcs=" << pt_mcs_in << "\n";
            pt_out << "# k / T_k / T_k+1 / attempts / accepted / rate / dbeta*sigma_E\n";

            RealType rate_min = 1.0, rate_sum = 0.0, x_max = 0.0;
            int k_worst = 0; // pair of temperatures with the lowest acceptance

            for (int k = 0; k < length - 1; ++k) {
                RealType T_k  = 1.0 / meas.beta_of(k);
                RealType T_k1 = 1.0 / meas.beta_of(k + 1);

                RealType rate = 0.0;
                if (swap_try[k] > 0)
                    rate = RealType(swap_ok[k]) / RealType(swap_try[k]);

                // check on the measured rate: the acceptance is controlled by dbeta * sigma_E, where
                // sigma_E = N * sqrt(<e^2> - <e>^2) is the width of the total energy distribution.
                // around 1.5 the acceptance is still ok, much above that and the chain is broken here
                RealType e1  = Results[2*length + k] * norm;
                RealType e2  = Results[3*length + k] * norm;
                RealType var = e2 - e1 * e1;
                if (var <= 0.0) // can go slightly negative because of rounding
                    var = 0.0;
                RealType x = std::fabs(meas.beta_of(k + 1) - meas.beta_of(k)) * RealType(Total) * std::sqrt(var);

                if (rate < rate_min) {
                    rate_min = rate;
                    k_worst  = k;
                }
                rate_sum += rate;
                if (x > x_max)
                    x_max = x;

                pt_out << k << " " << T_k << " " << T_k1 << " "
                       << swap_try[k] << " " << swap_ok[k] << " "
                       << rate << " " << x << "\n";
            }

            RealType rate_mean = rate_sum / RealType(length - 1);
            IntType pt_rounds  = total_mcs / pt_mcs_in;
            RealType trips_per_replica = RealType(round_trips) / RealType(length);

            std::string verdict = "OK";
            if (rate_min < 0.05)
                verdict = "BROKEN (grid too coarse)";
            else if (trips_per_replica < 1.0)
                verdict = "SHORT (chain intact, run too short)";

            pt_out << "# summary L=" << L
                   << " rate_min=" << rate_min << " (pair " << k_worst << ")"
                   << " rate_mean=" << rate_mean
                   << " pt_rounds=" << pt_rounds
                   << " round_trips=" << round_trips
                   << " per_replica=" << trips_per_replica
                   << " max_dbeta_sigmaE=" << x_max
                   << " verdict=" << verdict << "\n\n";

            std::cout << "PT check L=" << L
                      << ": acceptance min=" << std::fixed << std::setprecision(3) << rate_min
                      << " mean=" << rate_mean
                      << ", round trips/replica=" << std::setprecision(2) << trips_per_replica
                      << " over " << pt_rounds << " swap rounds"
                      << ", " << verdict << std::defaultfloat << std::endl;

            // total energy histograms, written to <o>_ehist.dat (one block per L). Row k is the histogram at temperature k
            // and bin b goes from E_lo + b*(E_hi-E_lo)/nbins to E_lo + (b+1)*(E_hi-E_lo)/nbins
            if (nbins > 0) {
                IntType n_under = 0, n_over = 0;
                for (int k = 0; k < length; ++k) {
                    n_under += ehist_under[k];
                    n_over  += ehist_over[k];
                }
                IntType n_total = IntType(total_mcs) * length;

                std::ofstream eh(base_name + "_ehist.dat", std::ios::app);
                eh << "# ehist L=" << L << " temperatures=" << length
                   << " padding=" << meas.n_pad
                   << " nbins=" << nbins
                   << " E_lo=" << std::setprecision(10) << e_lo
                   << " E_hi=" << e_hi
                   << " samples_per_T=" << total_mcs
                   << " outside=" << (n_under + n_over)
                   << " outside_frac=" << RealType(n_under + n_over) / RealType(n_total)
                   << std::setprecision(6) << "\n";
                eh << "# k / T / underflow / overflow / counts[0..nbins-1]\n";

                for (int k = 0; k < length; ++k) {
                    eh << k << " " << 1.0 / meas.beta_of(k) << " "
                       << ehist_under[k] << " " << ehist_over[k];
                    for (int b = 0; b < nbins; ++b)
                        eh << " " << ehist[k * nbins + b];
                    eh << "\n";
                }
                eh << "\n";
            }
        } // omp single
    } // omp parallel
} // Run()

// compiler now knows L and optimizes Run() accordingly
void Run_L(int L, int mcs, int pt_mcs, int burnin, int lag,
                RealType Ti, RealType Tf, RealType J1, RealType J2, RealType J3, RealType Jp,
                RealType W, int kernel, int n_rep, int n_ebins, int snap_every,
                bool random_start, const std::string& output) {
    switch(L) {
        case 6:
            Run<6>(mcs, pt_mcs, burnin, lag, Ti, Tf, J1, J2, J3, Jp, W, kernel, n_rep, n_ebins, snap_every, random_start, output);
            break;
        case 12:
            Run<12>(mcs, pt_mcs, burnin, lag, Ti, Tf, J1, J2, J3, Jp, W, kernel, n_rep, n_ebins, snap_every, random_start, output);
            break;
        case 24:
            Run<24>(mcs, pt_mcs, burnin, lag, Ti, Tf, J1, J2, J3, Jp, W, kernel, n_rep, n_ebins, snap_every, random_start, output);
            break;
        case 48:
            Run<48>(mcs, pt_mcs, burnin, lag, Ti, Tf, J1, J2, J3, Jp, W, kernel, n_rep, n_ebins, snap_every, random_start, output);
            break;
        default:
            std::cerr << "Error: System size L=" << L << " is not supported as a template parameter." << std::endl;
            break;
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cout << "Please provide a positive integer to seed the PRNG." << std::endl;
        return 1;
    }

    int int_param = std::stoi(argv[1]);
    int init_L, n_sizes, mcs, pt_mcs, burnin, lag, seed, n_ebins, kernel, snap_every, n_rep;
    bool random_start;
    RealType Ti, Tf, J1, J2, J3, Jp, W;
    Xoshiro256Plus initial_prng;

    /* NOTE:
     *   n_sizes  : number of system sizes (L) you want to simulate (e.g., 3 is L=init_L, 2*init_L, 4*init_L)
     *   pt_mcs   : number of mcs before a proposed swap with parallel tempering
     *   W        : nematic random-field strength (W = 0 recovers the clean model exactly)
     *   n_ebins  : bins in the per-temperature total-energy histogram written to <output>_ehist.dat.
     *              (0 switches the histograms off.)
     *   kernel   : spatial correlation kernel for the nematic random field.
     *              0 = uncorrelated, 1 = 6-site, 2 = 10-site,
     *              3 = 13-site, 4 = 18-site, 5 = 35-site. 
     *   snap_every: how often to append a configuration of the coldest replica to <o>_snap.dat,
     *              counted in parallel-tempering rounds.
     *              (0 switches them off.)
     *   n_rep     : number of replicas in [Ti, Tf]. Same for every system size L.
     *
     * Input file layout (all 19 values required, in this order):
     *
     *   init_L n_sizes random_start Ti Tf J1 J2 J3 Jp mcs pt_mcs burnin lag seed W n_ebins kernel snap_every n_rep
     *
     * N.B.: a decimal in an integer field (e.g. 2.5 for n_ebins) is an error rather than being cut to 2.
     */
    static const char* input_names[] = { "init_L", "n_sizes", "random_start", "Ti", "Tf", "J1", "J2", "J3", "Jp",
                                         "mcs", "pt_mcs", "burnin", "lag", "seed", "W", "n_ebins", "kernel",
                                         "snap_every", "n_rep" };
    constexpr std::size_t n_input = sizeof(input_names) / sizeof(input_names[0]);

    std::ifstream infile("NNIH_input.in");
    if (!infile) {
        std::cerr << "Error: cannot open NNIH_input.in" << std::endl;
        return 1;
    }

    std::vector<std::string> tokens;
    for (std::string t; infile >> t; )
        tokens.push_back(t);

    if (tokens.size() != n_input) {
        std::cerr << "Error: NNIH_input.in must hold exactly " << n_input << " values, found " << tokens.size()
                  << ". Expected order:\n  ";
        for (const char* name : input_names)
            std::cerr << " " << name;
        std::cerr << std::endl;
        return 1;
    }

    std::size_t next_token = 0;
    auto read_value = [&](auto& value) -> bool {
        std::istringstream is(tokens[next_token]);
        char leftover;
        const bool ok = static_cast<bool>(is >> value) && !(is >> leftover);
        if (!ok)
            std::cerr << "Error: cannot read " << input_names[next_token] << " from '" << tokens[next_token]
                      << "' (value " << next_token + 1 << " of " << n_input << ")." << std::endl;
        ++next_token;
        return ok;
    };

    if (!(read_value(init_L) && read_value(n_sizes) && read_value(random_start) && read_value(Ti) && read_value(Tf)
          && read_value(J1) && read_value(J2) && read_value(J3) && read_value(Jp) && read_value(mcs)
          && read_value(pt_mcs) && read_value(burnin) && read_value(lag) && read_value(seed) && read_value(W)
          && read_value(n_ebins) && read_value(kernel) && read_value(snap_every) && read_value(n_rep)))
        return 1;

    if (kernel < 0 || kernel > 5) {
        std::cerr << "Error: kernel must be 0, 1, 2, 3, 4 or 5 (got " << kernel << ")." << std::endl;
        return 1;
    }

    if (snap_every < 0) {
        std::cerr << "Error: snap_every must not be negative (got " << snap_every << ")." << std::endl;
        return 1;
    }

    if (n_rep < 2) {
        std::cerr << "Error: n_rep must be at least 2 (got " << n_rep << ")." << std::endl;
        return 1;
    }

    std::string output = "NNIH_" + std::to_string(int_param) + ".dat";

    // If this file exists, it's probably because that cluster node went offline and back on again
    // Its best not to overwrite or append anything to it to avoid corrupting the results...
    if (std::filesystem::exists(output)) {
        std::cout << "File: " << output << " already exists." << std::endl;
        return 1;
   }

    std::ofstream outfile(output);
    outfile << "# dim=3\n";
    outfile << "# J1=" << J1 << " J2=" << J2 << " J3=" << J3 << " Jp=" << Jp << "\n";
    outfile << "# W=" << W << " kernel=" << kernel << "\n";
    outfile << "# n_rep=" << n_rep << " n_ebins=" << n_ebins << " snap_every=" << snap_every << "\n";
    outfile << "# mcs=" << mcs << "\n";
    outfile << "# pt_mcs=" << pt_mcs << "\n";
    outfile << "# burnin=" << burnin << "\n";
    outfile << "# seed=" << seed << "\n";
    outfile << "# random start=" << random_start << "\n";
    outfile << "# L / T / <m^2> / <m^4> / <E> / <E^2> / <O^2> / <O^4>"
               " / <Nl^2> / <Nl^4> / <Ng^2> / <Ng^4>"
               " / <|psi_1|> / <|psi_2|> / <|psi_3|>"
               " / <|psi_1 psi_2 psi_3|>"
               " / <eta_1> / <eta_2> / <eta_3>"
               " / <|psi|> / <|Nl|> / <|Ng|> \n";
    outfile.close();

    // to find out the initial state of the prng at the seed, instantiate it and call seed()
    initial_prng.seed(seed);

   // Now set prng to a unique spot for this current node. (other nodes long_jump() accordingly until they reach a unique sequence)
    for (int i = 0; i < int_param; ++i) {
        initial_prng.long_jump();
    }

    // Now copy this initial state to the master state which will dictate from which part of the prng sequence this program will run on
    // (from now on, never call long_jump() again)
    for (int i = 0; i < 4; ++i) {
        master_state[i] = initial_prng.state[i];
    }

    int L = init_L;
    for (int irrelevant_var = 0; irrelevant_var < n_sizes; ++irrelevant_var) {
        Run_L(L, mcs, pt_mcs, burnin, lag, Ti, Tf, J1, J2, J3, Jp, W, kernel, n_rep, n_ebins, snap_every, random_start, output);
        L *= 2;
    }

    return 0;
}
