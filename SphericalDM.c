/*
 * SphericalDM -- spherical N-body evolution of isolated dark matter halos.
 *
 * Reference: Fulcher, Obied, Vafa, Wu & Zier,
 * The Core-Cusp Problem and the Cascading Dark Matter Tower,
 * https://arxiv.org/abs/2612.39898
 *
 * Full three-dimensional positions and velocities are evolved using a
 * spherical monopole gravity mesh and a global kick-drift-kick leapfrog.
 * CasDM is represented by repeated recoil kicks of fixed-mass tracers;
 * the individual KK masses and daughter multiplicities are not evolved.
 *
 * Units: kpc, km/s, Gyr, solar masses (Msun).
 * Build: cc -O3 -std=c11 SphericalDM.c -lm -o SphericalDM
 * See --help for the existing command-line interface.
 *
 * Lifetime conventions (paper Eqs. 34-39):
 *   tau_0       = physical number-average lifetime, approximately 7*t0/2
 *   bar_tau_0   = inverse mass-averaged rate, approximately h*tau_0
 *   tau_0_sim   = 2*bar_tau_0, approximately 2*h*tau_0
 *   h           = mean mass-weighted logarithmic mass decrement (~0.529)
 *
 * --tau supplies tau_0_sim directly; this executable does not multiply
 * it by 2*h. --h is parsed and validated but has no dynamical effect.
 * For t0=13.7 Gyr, the theoretical tau_0=47.95 Gyr corresponds to
 * --tau approximately 50.74 Gyr. The original defaults are retained.
 * --v0 supplies v_kick,0 (the effective simulated recoil speed in km/s).
 * --v0 0 disables decays (stable CDM control).
 *
 * Pairing modes:
 *   random: one stored tracer per particle, imported IC required; each
 *           trigger kicks it and a distinct equal-mass recoil partner.
 *   antipodal: one stored trajectory represents two opposite particles;
 *              the partner has implicit position -x and velocity -v.
 *              The event clock uses tau_0_sim/ratefactor (default 2).
 * The paper's shell-pair algorithm corresponds to random pairing with
 * central recoil. Antipodal pairing is a separate symmetry construction.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>
#include <errno.h>
#include <float.h>

/* Physical constants and initial-condition table resolution. */
#define G 4.30091e-6 /* kpc (km/s)^2 / Msun */
#define K 1.0227121650537077 /* (km/s)*Gyr -> kpc */
#define PI 3.14159265358979323846
#define NT 2600

/* -------------------------------------------------------------------------
 * 1. Utilities, random numbers and interpolation
 * ------------------------------------------------------------------------- */
static void die(const char *s)
{
    fprintf(stderr, "error: %s\n", s);
    exit(1);
}

static void *alloc(size_t n, size_t s)
{
    void *p = calloc(n, s);
    if (!p)
        die("allocation failed");
    return p;
}

/* SplitMix64 stream; each tracer stores its own state for the event clock. */
static uint64_t rng = 1;
static uint64_t random64(void)
{
    uint64_t z = (rng += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static double uniform(void)
{
    return ((random64() >> 11) + 0.5) * 0x1.0p-53;
}

/* Sample a unit vector uniformly on the sphere (uniform cos(theta), phi). */
static void direction(double *x)
{
    double z = 2 * uniform() - 1, a = 2 * PI * uniform(), q = sqrt(fmax(0, 1 - z * z));
    x[0] = q * cos(a);
    x[1] = q * sin(a);
    x[2] = z;
}

static double norm2(const double *x)
{
    return x[0] * x[0] + x[1] * x[1] + x[2] * x[2];
}

/* Binary search on a monotonic table; interp clamps outside its endpoints. */
static int bracket(const double *x, int n, double z)
{
    int l = 0, h = n - 1;
    while (h - l > 1) {
        int m = (h + l) / 2;
        if (x[m] <= z)
            l = m;
        else
            h = m;
    }
    return l;
}

static double interp(const double *x, const double *y, int n, double z)
{
    if (z <= x[0])
        return y[0];
    if (z >= x[n - 1])
        return y[n - 1];
    int i = bracket(x, n, z);
    return y[i] + (y[i + 1] - y[i]) * (z - x[i]) / (x[i + 1] - x[i]);
}

/* -------------------------------------------------------------------------
 * 2. Particle state and simulation configuration
 * ------------------------------------------------------------------------- */
typedef struct {
    double x[3], v[3], r, frac, acc, next, w;
    /* x, v: full phase space; r: cached radius |x| (kpc).
     * frac: volume fraction within the gravity bin (Eq. 32).
     * acc: coefficient multiplying x in dv/dt, including unit conversion K.
     * next: next trigger time (Gyr); w: represented mass (Msun).
     */
    uint64_t state; /* Saved RNG state of the trigger particle. */
    int bin;        /* Current gravity-mesh shell index. */
} Particle;
typedef struct {
    int n, nb; /* Requested particle count N; number of gravity bins. */
    double M, c, H, eps, dt, tstart, tend, t0, v0, tau, h, avg, taper;
    /* M=M_200 (Msun), c=r_200/r_s, H=H_0 (km/s/Mpc).
     * eps=epsilon (kpc), dt=Delta t (Gyr), tstart/tend=cosmic ages (Gyr).
     * t0=present cosmic age, v0=v_kick,0, tau=tau_0_sim (Gyr).
     * h=cascade coefficient (validated only); avg=final averaging window (Gyr).
     * taper=r_d/r_200, where r_d is the outer exponential scale.
     */
    uint64_t seed;
    int clock;
    const char *out, *radii;
} Config;

/* Original command-line defaults, in the Config field order above. */
static Config C = {40000, 512, 1e10, 15, 67.4, .05, .001, .7,    13.7, 13.7,
                   52,    49,  .529, .2, 2,    1,   1,    "run", NULL};

/* Recoil search options: independent of the gravitational radial mesh. */
static double recoil_shell_kpc = .04;
static int central_kicks = 1;
static double recoil_max_dp_rel = 0, recoil_max_dj_rel = 0, recoil_max_sep = 0;
static const char *icfile = NULL;
static double ratefactor = 2;
static int random_pair = 0;
static int save_radial = 0, avg_samples = 0, save_history = 0;
static const char *snap_times = NULL;

/* Halo scales: rt=r_d, mtot=total represented mass, mp=mass per stored
 * trajectory. Mesh arrays: edge=R_b, edge3=R_b^3, hist=M_b,
 * cum[b]=sum of masses in shells interior to R_b, phiD=diagnostic Phi.
 */
static double r200, rs, rt, mtot, mp, dl, *edge, *edge3, *hist, *cum, *phiD;
/* Internal IC tables: r, M(<r), rho, relative potential Psi=-Phi,
 * relative binding energy E, isotropic distribution f(E), and its envelope.
 */
static double tr[NT], tm[NT], rho[NT], psi[NT], E[NT], df[NT], env[NT];

/* -------------------------------------------------------------------------
 * 3. Initial halo: regularized NFW profile and Eddington inversion
 * ------------------------------------------------------------------------- */

/* Unnormalized NFW density with r replaced by sqrt(r^2+epsilon^2)
 * inside r_200. Outside r_200, use the exponential taper of Eqs. 40-41
 * with configurable r_d=rt; the exponent uses the unregularized NFW slope.
 * The density is continuous at r_200; slope matching is approximate for
 * nonzero epsilon. initial_table() sets M(<r_200)=M_200.
 */
static double density(double r)
{
    double s = hypot(r, C.eps) / rs;
    if (r <= r200)
        return 1 / (s * (1 + s) * (1 + s));
    double sc = hypot(r200, C.eps) / rs;
    double d = r200 / rt - (1 + 3 * C.c) / (1 + C.c);
    return pow(r / r200, d) * exp(-(r - r200) / rt) / (sc * (1 + sc) * (1 + sc));
}

/* d ln(rho)/dr, used to construct d rho/d Psi. */
static double logderiv(double r)
{
    double s = hypot(r, C.eps);
    if (r > r200)
        return (r200 / rt - (1 + 3 * C.c) / (1 + C.c)) / r - 1 / rt;
    return -r / (s * s) - 2 * r / (s * (rs + s));
}

static void initial_table(void)
{
    double H = C.H / 1000.;
    r200 = cbrt(G * C.M / (100 * H * H));
    rs = r200 / C.c;
    rt = C.taper * r200;
    double lo = C.eps * 1e-3, hi = 1000 * r200;
    /* Integrate 4*pi*r^2*rho on a logarithmic radius grid. */
    tr[0] = lo;
    tm[0] = 4 * PI / 3 * lo * lo * lo * density(lo);
    rho[0] = density(lo);
    for (int i = 1; i < NT; i++) {
        tr[i] = lo * exp(log(hi / lo) * i / (NT - 1.));
        rho[i] = density(tr[i]);
        tm[i] = tm[i - 1] + 2 * PI * (tr[i - 1] * tr[i - 1] * rho[i - 1] + tr[i] * tr[i] * rho[i]) *
                                (tr[i] - tr[i - 1]);
    }
    /* Set the normalization rho_s from the requested M_200. */
    double a = C.M / interp(tr, tm, NT, r200);
    for (int i = 0; i < NT; i++) {
        tm[i] *= a;
        rho[i] *= a;
    }
    mtot = tm[NT - 1];
    mp = mtot / (C.n / 2); /* one stored representative = two physical particles */
    /* Integrate the relative potential inward from the outer boundary. */
    psi[NT - 1] = G * mtot / tr[NT - 1];
    for (int i = NT - 2; i >= 0; i--) {
        double ga = G * tm[i] / (tr[i] * tr[i]), gb = G * tm[i + 1] / (tr[i + 1] * tr[i + 1]);
        psi[i] = psi[i + 1] + .5 * (ga + gb) * (tr[i + 1] - tr[i]);
    }
    /* Eddington inversion: f(E) = 1/(sqrt(8)*pi^2) times the integral
     * of (d^2 rho/d Psi^2)/sqrt(E-Psi) from 0 to E. Approximate the
     * second derivative as piecewise constant, integrate each interval,
     * and reverse the radial grid to ascending Psi. Set d rho/d Psi=0
     * at Psi=0 (outer boundary term).
     */
    static double pe[NT + 1], der[NT + 1];
    pe[0] = 0;
    der[0] = 0;
    for (int j = 0; j < NT; j++) {
        int i = NT - 1 - j;
        pe[j + 1] = psi[i];
        der[j + 1] = -rho[i] * logderiv(tr[i]) * tr[i] * tr[i] / (G * tm[i]);
    }
    double worst = 0, peak = 0;
    for (int j = 0; j < NT; j++) {
        E[j] = pe[j + 1];
        double sum = 0;
        for (int i = 0; i <= j; i++) {
            double b = pe[i + 1], aa = pe[i], slope = (der[i + 1] - der[i]) / (b - aa);
            double root = sqrt(fmax(0, E[j] - aa)), root2 = sqrt(fmax(0, E[j] - b));
            sum += 2 * slope * (b - aa) / (root + root2);
        }
        double f = sum / (sqrt(8.) * PI * PI);
        if (!isfinite(f))
            die("nonfinite distribution function");
        if (f < 0)
            worst = fmin(worst, f);
        else
            peak = fmax(peak, f);
        df[j] = fmax(0, f);
        env[j] = j ? fmax(env[j - 1], df[j]) : df[j];
    }
    /* A significant negative DF is not a physical isotropic equilibrium. */
    if (worst < -1e-6 * peak)
        die("negative Eddington DF: check density profile");
    fprintf(stderr, "IC: r200=%.6g rs=%.6g total_mass=%.9g DF_negative_min=%.3g DF_max=%.3g\n",
            r200, rs, mtot, worst, peak);
}

/* -------------------------------------------------------------------------
 * 4. CasDM event clock and phase-space initialization
 * ------------------------------------------------------------------------- */
/* Poisson process: Gamma(t)=t0/(T*t).
 * P(no trigger between t and t')=(t'/t)^(-t0/T), cf. Eq. 30.
 * Inverse survival sampling yields t'=t*exp[-(T/t0)*ln(U)].
 * T is the supplied trigger lifetime, or its mode-dependent rescaling.
 */
static double next_event(double t, double T)
{
    if (C.v0 == 0 || !isfinite(T))
        return INFINITY;
    double a = -log(uniform()) * T / C.t0;
    if (a > log(DBL_MAX) - log(t))
        return INFINITY;
    return t * exp(a);
}

/* Interpolated isotropic f(E); zero for unbound energies E<=0. */
static double fval(double e)
{
    if (e <= 0)
        return 0;
    if (e < E[0])
        return df[0] * e / E[0];
    return interp(E, df, NT, e);
}

/* Built-in isotropic equilibrium sampler (antipodal mode).
 * Stratify enclosed mass, then rejection-sample speed from v^2*f(Psi-v^2/2).
 * Position and velocity directions are sampled independently and isotropically.
 */
static void init_particles(Particle *p, int n, double T)
{
    for (int i = 0; i < n; i++) {
        double mass = mtot * (i + uniform()) / n;
        double r = mass < tm[0] ? tr[0] * cbrt(mass / tm[0]) : interp(tm, tr, NT, mass);
        double pot = interp(tr, psi, NT, r), vmax = sqrt(2 * pot),
               bound = env[pot >= E[NT - 1] ? NT - 1 : bracket(E, NT, pot) + 1];
        if (!(bound > 0))
            die("invalid DF envelope");
        double v = 0;
        int accepted = 0;
        for (int k = 0; k < 100000; k++) {
            v = vmax * cbrt(uniform());
            if (uniform() * bound <= fval(pot - .5 * v * v)) {
                accepted = 1;
                break;
            }
        }
        if (!accepted)
            die("velocity rejection failed");
        direction(p[i].x);
        direction(p[i].v);
        for (int j = 0; j < 3; j++) {
            p[i].x[j] *= r;
            p[i].v[j] *= v;
        }
    }
    /* Initialize clocks only after phase-space sampling so CDM/CasDM share the same IC. */
    for (int i = 0; i < n; i++)
        p[i].state = random64(), p[i].w = mp;
    for (int i = 0; i < n; i++) {
        rng = p[i].state;
        p[i].next = next_event(C.tstart, T);
        p[i].state = rng;
    }
}

/* Imported IC binary layout (native byte order, 8-byte fields):
 * uint64 count, double total_mass, then count records of six doubles
 * [x,y,z,vx,vy,vz]. The count must match the number of stored trajectories.
 */
static void imported_particles(Particle *p, int n, double T)
{
    FILE *f = fopen(icfile, "rb");
    if (!f)
        die("cannot open binary IC");
    double mass;
    uint64_t count;
    if (fread(&count, 8, 1, f) != 1 || fread(&mass, 8, 1, f) != 1 || count != (uint64_t)n ||
        !isfinite(mass) || !(mass > 0))
        die("bad IC header: --n must match selected pairing mode");
    mtot = mass;
    mp = mass / n;
    fprintf(stderr, "Imported IC: total_mass=%.12g independent=%d\n", mtot, n);
    for (int i = 0; i < n; i++) {
        if (fread(p[i].x, 8, 3, f) != 3 || fread(p[i].v, 8, 3, f) != 3)
            die("truncated IC");
        for (int j = 0; j < 3; j++)
            if (!isfinite(p[i].x[j]) || !isfinite(p[i].v[j]))
                die("invalid IC phase space");
        p[i].w = mp;
        p[i].state = random64();
    }
    if (fgetc(f) != EOF)
        die("extra IC bytes");
    fclose(f);
    double sum = 0;
    for (int i = 0; i < n; i++)
        sum += p[i].w;
    if (fabs(sum / mtot - 1) > 1e-8)
        die("IC mass mismatch");
    for (int i = 0; i < n; i++) {
        rng = p[i].state;
        p[i].next = next_event(C.tstart, T);
        p[i].state = rng;
    }
}

/* -------------------------------------------------------------------------
 * 5. Spherical monopole gravity (paper Eqs. 32-33)
 * ------------------------------------------------------------------------- */
/* Fixed shell boundaries: [0,epsilon] then logarithmic shells extending
 * to 1000*r_200. The central cell and volume interpolation regularize
 * the monopole force; this is not pairwise Plummer force softening.
 */
static void grid_init(void)
{
    int n = C.nb;
    edge = alloc(n + 1, sizeof(double));
    edge3 = alloc(n + 1, sizeof(double));
    hist = alloc(n, sizeof(double));
    cum = alloc(n + 1, sizeof(double));
    phiD = alloc(n + 1, sizeof(double));
    dl = log(1000 * r200 / C.eps) / (n - 1);
    for (int i = 1; i <= n; i++) {
        edge[i] = C.eps * exp((i - 1) * dl);
        edge3[i] = edge[i] * edge[i] * edge[i];
    }
}

static int locate(double r)
{
    if (r < C.eps)
        return 0;
    int i = 1 + (int)(log(r / C.eps) / dl);
    if (i >= C.nb)
        return C.nb - 1;
    return i;
}

/* Uniform density within shell b: (r^3-R_b^3)/(R_{b+1}^3-R_b^3). */
static double frac(double r, int i)
{
    double r3 = r * r * r;
    return fmax(0, fmin(1, (r3 - edge3[i]) / (edge3[i + 1] - edge3[i])));
}

/* Mesh-interpolated M(<r), including all tracer masses (for profiles). */
static double mass_at(double r)
{
    if (r >= edge[C.nb])
        return cum[C.nb];
    int b = locate(r);
    return cum[b] + hist[b] * frac(r, b);
}

/* Rebuild shell masses and prefix sums, then compute each particle's
 * acceleration with its own represented mass excluded (Eq. 32).
 * a_i=-G*M_i(<r_i)*x_i/r_i^3 (Eq. 33). K converts acceleration to
 * velocity change per Gyr. If halfdt is nonzero, also apply the kick.
 * Work scales as O(N+nb). DGDM_REFERENCE_FORCE retains the reference
 * implementation without cached bin reuse / fused velocity updates.
 */
static void force_kick(Particle *p, int n, double halfdt)
{
    memset(hist, 0, C.nb * sizeof(double));
    for (int i = 0; i < n; i++) {
        double r = sqrt(norm2(p[i].x));
        if (!isfinite(r) || r >= edge[C.nb])
            die("particle left radial mesh or nonfinite position");
        p[i].r = r;
#ifndef DGDM_REFERENCE_FORCE
        int bprev = p[i].bin;
        if (!(r > edge[bprev] * (1. + 1e-12) && r < edge[bprev + 1] * (1. - 1e-12)))
            p[i].bin = locate(r);
#else
        p[i].bin = locate(r);
#endif
        p[i].frac = frac(r, p[i].bin);
        hist[p[i].bin] += p[i].w;
    }
    cum[0] = 0;
    for (int b = 0; b < C.nb; b++)
        cum[b + 1] = cum[b] + hist[b];
    for (int i = 0; i < n; i++) {
        double r = p[i].r;
        /* Exclude the stored tracer's mass; in antipodal mode this also
         * excludes the implicit partner, an O(1/N) mass correction.
         */
        int b = p[i].bin;
        double m = cum[b] + fmax(0, hist[b] - p[i].w) * p[i].frac;
        p[i].acc = r > 0 ? -G * K * m / (r * r * r) : 0;
#ifndef DGDM_REFERENCE_FORCE
        if (halfdt != 0)
            for (int j = 0; j < 3; j++)
                p[i].v[j] += halfdt * p[i].acc * p[i].x[j];
#endif
    }
#ifdef DGDM_REFERENCE_FORCE
    if (halfdt != 0)
        for (int i = 0; i < n; i++)
            for (int j = 0; j < 3; j++)
                p[i].v[j] += halfdt * p[i].acc * p[i].x[j];
#endif
}

/* -------------------------------------------------------------------------
 * 6. Energy diagnostics and output profiles
 * ------------------------------------------------------------------------- */
/* Magnitude of the mesh gravitational field, without self subtraction. */
static double grid_g(double r, int b, double *mass)
{
    if (r == 0)
        return 0;
    double m = mass[b] + hist[b] * frac(r, b);
    return G * m / (r * r);
}

/* Potential diagnostic: integrate mesh force using Simpson quadrature per shell. */
static void potentials(void)
{
    int n = C.nb;
    phiD[n] = -G * mtot / edge[n];
    for (int b = n - 1; b >= 0; b--) {
        double a = edge[b], z = edge[b + 1], m = .5 * (a + z);
        phiD[b] = phiD[b + 1] -
                  (z - a) / 6 * (grid_g(a, b, cum) + 4 * grid_g(m, b, cum) + grid_g(z, b, cum));
    }
}

static double pot_at(double r, int b)
{
    double *ph = phiD;
    double z = edge[b + 1], m = .5 * (r + z);
    return ph[b + 1] -
           (z - r) / 6 * (grid_g(r, b, cum) + 4 * grid_g(m, b, cum) + grid_g(z, b, cum));
}

/* Report kinetic and approximate mesh potential energies (Msun*(km/s)^2),
 * enclosed masses, maximum speed, timestep diagnostic and mean kick receipts.
 * heat is the accumulated realized kinetic energy change from recoil events;
 * it includes the velocity-dependent cross term, not only the mean heating.
 */
static void diagnostics(FILE *f, Particle *p, int n, double t, uint64_t events, double heat,
                        double receipts)
{
    potentials();
    double kin = 0, ud = 0, maxv = 0, maxomega = 0;
    for (int i = 0; i < n; i++) {
        double v2 = norm2(p[i].v);
        kin += .5 * p[i].w * v2;
        ud += .5 * p[i].w * pot_at(p[i].r, p[i].bin);
        maxv = fmax(maxv, sqrt(v2));
        maxomega = fmax(maxomega, sqrt(fabs(p[i].acc) * K));
    }
    fprintf(f, "%.9g,%llu,%.12g,%.12g,%.12g,%.12g,%.9g,%.9g,%.9g,%.9g,%.9g,%.12g\n", t,
            (unsigned long long)events, heat, kin, ud, kin + ud, mass_at(.5), mass_at(1),
            mass_at(r200), maxv, C.dt * maxomega, receipts / mtot);
    fflush(f);
}

static FILE *out_file(const char *s)
{
    char path[1024];
    if (snprintf(path, sizeof path, "%s_%s.csv", C.out, s) >= (int)sizeof path)
        die("output path too long");
    FILE *f = fopen(path, "w");
    if (!f)
        die("cannot open output");
    return f;
}

/* Requested profile radii (kpc), or 100 logarithmically spaced defaults. */
static double *get_radii(int *nr)
{
    if (!C.radii) {
        *nr = 100;
        double *r = alloc(*nr, sizeof(double));
        for (int i = 0; i < *nr; i++)
            r[i] = C.eps * .5 * exp(log(r200 / (C.eps * .5)) * i / (*nr - 1.));
        return r;
    }
    FILE *f = fopen(C.radii, "r");
    if (!f)
        die("cannot read radii");
    int n = 0, cap = 128;
    double *r = alloc(cap, sizeof(double));
    char line[512];
    double x;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || sscanf(line, "%lf", &x) != 1)
            continue;
        if (!(x > 0) || !isfinite(x) || x >= edge[C.nb])
            die("invalid observation radius");
        if (n == cap) {
            cap *= 2;
            double *tmp = realloc(r, cap * sizeof(double));
            if (!tmp)
                die("allocation failed");
            r = tmp;
        }
        r[n++] = x;
    }
    fclose(f);
    if (!n)
        die("empty radii file");
    *nr = n;
    return r;
}

/* Exact enclosed counts at requested output radii (strict r<R). Runs only at initial/final output. */
static void exact_masses(const Particle *p, int n, const double *rad, int nr, double *mass)
{
    for (int j = 0; j < nr; j++)
        mass[j] = 0;
    int ordered = 1;
    for (int j = 1; j < nr; j++)
        if (rad[j] < rad[j - 1])
            ordered = 0;
    if (ordered) {
        for (int i = 0; i < n; i++) {
            if (p[i].r >= rad[nr - 1])
                continue;
            int l = 0, h = nr - 1;
            while (l < h) {
                int m = (l + h) / 2;
                if (p[i].r < rad[m])
                    h = m;
                else
                    l = m + 1;
            }
            mass[l] += p[i].w;
        }
        for (int j = 1; j < nr; j++)
            mass[j] += mass[j - 1];
    } else {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < nr; j++)
                if (p[i].r < rad[j])
                    mass[j] += p[i].w;
    }
}

/* Exact enclosed mass at 81 fixed radii; snapshot time is elapsed Gyr. */
static void snapshot(FILE *f, double t, Particle *p, int n)
{
    double r[81];
    double counts[81] = {0}, total = 0;
    for (int j = 0; j <= 80; j++)
        r[j] = .06 * exp(log(150. / .06) * j / 80.);
    for (int i = 0; i < n; i++) {
        double x = p[i].r;
        if (x >= r[80])
            continue;
        int lo = 0, hi = 80;
        while (lo < hi) {
            int m = (lo + hi) / 2;
            if (x < r[m])
                hi = m;
            else
                lo = m + 1;
        }
        counts[lo] += p[i].w;
    }
    for (int j = 0; j <= 80; j++) {
        total += counts[j];
        fprintf(f, "%.9g,%.9g,%.12g\n", t - C.tstart, r[j], total);
    }
    fflush(f);
}

/* Save exact sorted physical radii (one per independent trajectory), with
   uniform tracer mass including the implicit antipodal member if present. */
typedef struct {
    double r;
} Radial;
static int cmp_radius(const void *a, const void *b)
{
    double x = ((const Radial *)a)->r, y = ((const Radial *)b)->r;
    return (x > y) - (x < y);
}

/* Binary output: uint64 count, double mass per tracer, count sorted doubles r. */
static void radial_binary(const Particle *p, int n, const char *stage)
{
    char path[1024];
    if (snprintf(path, sizeof path, "%s_%s_radial.bin", C.out, stage) >= (int)sizeof path)
        die("output path too long");
    FILE *f = fopen(path, "wb");
    if (!f)
        die("cannot write radial binary");
    uint64_t count = (uint64_t)n;
    double marker = mp;
    Radial *r = alloc(n, sizeof(Radial));
    double *buf = alloc(n, sizeof(double));
    for (int i = 0; i < n; i++) {
        r[i].r = p[i].r;
    }
    qsort(r, n, sizeof(Radial), cmp_radius);
    for (int i = 0; i < n; i++)
        buf[i] = r[i].r;
    if (fwrite(&count, 8, 1, f) != 1 || fwrite(&marker, 8, 1, f) != 1 ||
        fwrite(buf, 8, n, f) != (size_t)n)
        die("radial write failed");
    if (fclose(f) != 0) {
        die("radial close failed");
    }
    free(r);
    free(buf);
}

/* Convert elapsed snapshot times to cosmic ages; defaults are 4.89, 9.78 Gyr. */
static int snapshot_times(double *targets)
{
    int n = 0;
    double dur = C.tend - C.tstart;
    if (snap_times) {
        FILE *f = fopen(snap_times, "r");
        if (!f)
            die("cannot open snapshot time list");
        double x;
        while (fscanf(f, "%lf", &x) == 1) {
            if (n >= 1000 || !isfinite(x) || x <= 0 || x >= dur - 1e-9 ||
                (n && x <= targets[n - 1] - C.tstart))
                die("snapshot times must be strictly increasing inside interval");
            targets[n++] = C.tstart + x;
        }
        if (!feof(f))
            die("invalid snapshot time list");
        fclose(f);
    } else {
        if (dur > 4.89)
            targets[n++] = C.tstart + 4.89;
        if (dur > 9.78)
            targets[n++] = C.tstart + 9.78;
    }
    return n;
}

/* -------------------------------------------------------------------------
 * 7. Command-line parsing and validation
 * ------------------------------------------------------------------------- */
static void options(int argc, char **argv)
{
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--help")) {
            puts(
                "SphericalDM --n 40000 --mass 1e10 --c 15 --h0 67.4 --eps .05 --bins 512 --dt .001 --start .7 --end 13.7 --t0 13.7 --v0 52 --tau 49 --h .529 --clock trigger --seed 1 --average .2 --taper 2 --out run [--ic binary] [--pairing random|antipodal] [--shell-width-kpc .04 (adaptive base; 0=global)] [--kick-direction central|isotropic] [--ratefactor 1|2] [--radii radii.csv] [--save-radial 0|1] [--avg-samples N] [--snap-times file --save-history 1]");
            exit(0);
        }
        if (++i >= argc)
            die("missing option value");
        char *s = argv[i];
        double z = 0;
        if (!strcmp(a, "--ic")) {
            icfile = s;
            continue;
        }
        if (!strcmp(a, "--snap-times")) {
            snap_times = s;
            continue;
        }
        if (!strcmp(a, "--pairing")) {
            if (!strcmp(s, "random"))
                random_pair = 1;
            else if (!strcmp(s, "antipodal"))
                random_pair = 0;
            else
                die("pairing must be random or antipodal");
            continue;
        }
        if (!strcmp(a, "--kick-direction")) {
            if (!strcmp(s, "central"))
                central_kicks = 1;
            else if (!strcmp(s, "isotropic"))
                central_kicks = 0;
            else
                die("kick-direction must be central or isotropic");
            continue;
        }
        if (!strcmp(a, "--out")) {
            C.out = s;
            continue;
        }
        if (!strcmp(a, "--radii")) {
            C.radii = s;
            continue;
        }
        if (!strcmp(a, "--clock")) {
            if (!strcmp(s, "note"))
                C.clock = 0;
            else if (!strcmp(s, "trigger"))
                C.clock = 1;
            else
                die("clock must be note or trigger");
            continue;
        }
        if (!strcmp(a, "--seed")) {
            char *e;
            C.seed = strtoull(s, &e, 10);
            if (*e)
                die("invalid seed");
            continue;
        }
        char *e;
        z = strtod(s, &e);
        if (*e || !isfinite(z))
            die("invalid numeric option");
#define ARG(name, field)                                                                           \
    if (!strcmp(a, name)) {                                                                        \
        C.field = z;                                                                               \
        continue;                                                                                  \
    }
        if (!strcmp(a, "--save-history")) {
            save_history = (int)z;
            continue;
        }
        if (!strcmp(a, "--avg-samples")) {
            avg_samples = (int)z;
            continue;
        }
        if (!strcmp(a, "--ratefactor")) {
            ratefactor = z;
            continue;
        }
        if (!strcmp(a, "--save-radial")) {
            if (z != 0 && z != 1)
                die("save-radial must be 0 or 1");
            save_radial = (int)z;
            continue;
        }
        if (!strcmp(a, "--shell-width-kpc")) {
            if (z < 0)
                die("negative shell width");
            recoil_shell_kpc = z;
            continue;
        }
        ARG("--n", n)
        ARG("--mass", M)
        ARG("--c", c)
        ARG("--h0", H)
        ARG("--eps", eps)
        ARG("--bins", nb)
        ARG("--dt", dt)
        ARG("--start", tstart)
        ARG("--end", tend)
        ARG("--t0", t0)
        ARG("--v0", v0)
        ARG("--tau", tau) /* Simulation trigger lifetime, not physical tau_0. */
        ARG("--h", h)     /* Accepted and validated; no internal conversion. */
        ARG("--average", avg)
        ARG("--taper", taper)
#undef ARG
        die("unknown option");
    }
    if (ratefactor <= 0 || C.n < 200 || (!random_pair && C.n % 2) || C.nb < 32 || C.nb > 100000 ||
        C.M <= 0 || C.c <= 0 || C.H <= 0 || C.eps <= 0 || C.dt <= 0 || C.tstart <= 0 ||
        C.tend <= C.tstart || C.t0 <= 0 || C.v0 < 0 || C.tau <= 0 || C.h <= 0 || C.avg < 0 ||
        C.taper <= 0)
        die("invalid parameters (n must be even)");
    if (random_pair && (!icfile || ratefactor != 2))
        die("random pairing needs --ic and --ratefactor 2");
    if (avg_samples < 0 ||
        (avg_samples && (avg_samples < 2 || C.avg <= 0 || C.avg > C.tend - C.tstart)))
        die("invalid averaging settings");
    if (C.tstart + C.dt == C.tstart)
        die("timestep too small");
}


/* -------------------------------------------------------------------------
 * 8. Adaptive radial recoil pairing (random mode)
 * ------------------------------------------------------------------------- */
/* DGDM_RADIAL_RECOIL_ADAPTIVE_V2 */
/* Equal-mass recoil partners are uniform over other particles in the same
   smallest occupied dyadic radial shell containing the trigger. Independent of gravity mesh. */


/* Contiguous member list and prefix offsets for base recoil shells.
 * recoil_slot maps each particle back to its position in the member list.
 * Capacities permit reuse of the allocation on later timesteps.
 */
static size_t recoil_nshell = 0, recoil_capacity = 0, recoil_member_capacity = 0;
static size_t *recoil_offsets = NULL, *recoil_cursor = NULL;
static int *recoil_members = NULL;
static size_t *recoil_slot = NULL;
static uint64_t recoil_attempts = 0, recoil_expanded = 0;
static uint64_t recoil_levels[8 * sizeof(size_t)] = {0};
static unsigned recoil_max_level = 0;
static double recoil_max_dr = 0;

static void *recoil_resize(void *p, size_t n, size_t s)
{
    if (s && n > SIZE_MAX / s)
        die("recoil shell allocation overflow");
    void *q = realloc(p, n * s);
    if (!q)
        die("recoil shell allocation failed");
    return q;
}

static size_t recoil_shell_id(double r)
{
    double b = floor(r / recoil_shell_kpc);
    /* Leave room for the terminal offset and avoid unsafe double->size_t. */
    if (!isfinite(b) || b < 0 || b >= (double)(SIZE_MAX / 4))
        die("invalid recoil shell index");
    return (size_t)b;
}

static void recoil_report(void)
{
    fprintf(stderr,
            "recoil_pairing=%s shell_width_kpc=%.9g "
            "attempted=%llu singleton_skipped=0 skipped_fraction=0 "
            "expanded=%llu expanded_fraction=%.9g max_expansion_level=%u "
            "max_shell_width_kpc=%.9g max_abs_dr_kpc=%.9g\n",
            recoil_shell_kpc > 0 ? "adaptive_radial_shell" : "global", recoil_shell_kpc,
            (unsigned long long)recoil_attempts, (unsigned long long)recoil_expanded,
            recoil_attempts ? (double)recoil_expanded / recoil_attempts : 0.0, recoil_max_level,
            recoil_attempts ? ldexp(recoil_shell_kpc, recoil_max_level) : 0.0, recoil_max_dr);
    if (recoil_shell_kpc > 0)
        for (unsigned l = 0; l <= recoil_max_level; ++l)
            fprintf(stderr, "recoil_level=%u width_kpc=%.9g events=%llu\n", l,
                    ldexp(recoil_shell_kpc, l), (unsigned long long)recoil_levels[l]);
    free(recoil_offsets);
    free(recoil_cursor);
    free(recoil_members);
    free(recoil_slot);
}

/* Build after the position drift/force update, before the first recoil.
   Kicks change velocity only, so this index stays valid through the step. */
static void recoil_build(const Particle *p, int n)
{

    if (recoil_shell_kpc == 0)
        return;
    double rmax = 0;
    for (int i = 0; i < n; ++i)
        rmax = fmax(rmax, p[i].r);
    recoil_nshell = recoil_shell_id(rmax) + 1;
    if (recoil_nshell > recoil_capacity) {
        recoil_capacity = recoil_nshell;
        recoil_offsets = recoil_resize(recoil_offsets, recoil_capacity + 1, sizeof *recoil_offsets);
        recoil_cursor = recoil_resize(recoil_cursor, recoil_capacity, sizeof *recoil_cursor);
    }
    if ((size_t)n > recoil_member_capacity) {
        recoil_member_capacity = (size_t)n;
        recoil_members =
            recoil_resize(recoil_members, recoil_member_capacity, sizeof *recoil_members);
        recoil_slot = recoil_resize(recoil_slot, recoil_member_capacity, sizeof *recoil_slot);
    }
    memset(recoil_cursor, 0, recoil_nshell * sizeof *recoil_cursor);
    for (int i = 0; i < n; ++i) {
        size_t b = recoil_shell_id(p[i].r);
        ++recoil_cursor[b];
#ifndef DGDM_REFERENCE_FORCE
        recoil_slot[i] = b;
#endif
    }
    recoil_offsets[0] = 0;
    for (size_t b = 0; b < recoil_nshell; ++b) {
        recoil_offsets[b + 1] = recoil_offsets[b] + recoil_cursor[b];
        recoil_cursor[b] = recoil_offsets[b];
    }
    for (int i = 0; i < n; ++i) {
#ifdef DGDM_REFERENCE_FORCE
        size_t b = recoil_shell_id(p[i].r);
#else
        size_t b = recoil_slot[i];
#endif
        size_t q = recoil_cursor[b]++;
        recoil_members[q] = i;
        recoil_slot[i] = q;
    }
}

/* For fixed distinct positions and equal masses, opposite impulses conserve
   angular momentum iff the impulse is parallel to the separation. Random
   sign retains zero conditional mean impulse and the original two RNG draws.
   At coincident positions any direction conserves angular momentum. */
static void pair_direction(const Particle *a, const Particle *b, double *u)
{
    double d[3];
    for (int k = 0; k < 3; k++)
        d[k] = a->x[k] - b->x[k];
    double sep = sqrt(norm2(d));
    if (sep > recoil_max_sep)
        recoil_max_sep = sep;
    direction(u); /* consume the same two uniform draws as the supplied solver */
    if (central_kicks && sep > 0) {
        double sign = u[2] < 0 ? -1. : 1.;
        for (int k = 0; k < 3; k++)
            u[k] = sign * d[k] / sep;
    }
}

/* Equal masses reduce Eq. 31 to Delta v_i=+v_kick*u, Delta v_j=-v_kick*u.
 * Return Delta E/mp=(v_i-v_j).Delta v + |Delta v|^2, whose conditional
 * mean is v_kick^2 for a symmetric direction distribution. Momentum is
 * conserved by opposite impulses; central directions also conserve
 * angular momentum, up to floating-point roundoff.
 */
static double pair_kick(Particle *a, Particle *b, double kick)
{
    double u[3], va[3], vb[3], da[3], db[3], sum[3];
    pair_direction(a, b, u);
    double de = 0;
    for (int k = 0; k < 3; k++) {
        va[k] = a->v[k];
        vb[k] = b->v[k];
        double dv = kick * u[k];
        de += (va[k] - vb[k]) * dv + dv * dv;
        a->v[k] += dv;
        b->v[k] -= dv;
        da[k] = a->v[k] - va[k];
        db[k] = b->v[k] - vb[k];
        sum[k] = da[k] + db[k];
    }
    /* Normalize rounding errors by pair impulse and origin-based lever arms. */
    if (kick > 0) {
        double dj[3];
        for (int k = 0; k < 3; k++) {
            int l = (k + 1) % 3, m = (k + 2) % 3;
            dj[k] = a->x[l] * da[m] - a->x[m] * da[l] + b->x[l] * db[m] - b->x[m] * db[l];
        }
        double den = kick * (sqrt(norm2(a->x)) + sqrt(norm2(b->x)));
        recoil_max_dp_rel = fmax(recoil_max_dp_rel, sqrt(norm2(sum)) / kick);
        if (den > 0)
            recoil_max_dj_rel = fmax(recoil_max_dj_rel, sqrt(norm2(dj)) / den);
    }
    return de;
}

static int recoil_partner(const Particle *p, int n, int i)
{
    ++recoil_attempts;
    int j;
    if (recoil_shell_kpc == 0) {
        j = (int)(uniform() * (n - 1));
        if (j >= n - 1)
            j = n - 2;
        if (j >= i)
            ++j;
    } else {
        /* Merge adjacent, aligned base shells only when the current shell
           contains no other particle. Prefix offsets make each trial O(1).
           Eventually the merged shell includes all particles (n >= 2). */
        size_t b = recoil_shell_id(p[i].r), span = 1, left = b, right = b + 1;
        size_t lo = recoil_offsets[left], count = recoil_offsets[right] - lo;
        unsigned level = 0;
        while (count < 2) {
            if (span >= recoil_nshell || span > SIZE_MAX / 2)
                die("cannot find recoil partner");
            span *= 2;
            ++level;
            left = (b / span) * span;
            right = left + span;
            if (right > recoil_nshell)
                right = recoil_nshell;
            lo = recoil_offsets[left];
            count = recoil_offsets[right] - lo;
        }
        if (level)
            ++recoil_expanded;
        ++recoil_levels[level];
        if (level > recoil_max_level)
            recoil_max_level = level;
        size_t q = lo + (size_t)(uniform() * (count - 1));
        /* uniform() may round to 1 in this solver; guard the upper edge. */
        if (q >= lo + count - 1)
            q = lo + count - 2;
        if (q >= recoil_slot[i])
            ++q;
        j = recoil_members[q];
    }
    double dr = fabs(p[i].r - p[j].r);
    if (dr > recoil_max_dr)
        recoil_max_dr = dr;
    return j;
}


/* -------------------------------------------------------------------------
 * 9. Global leapfrog evolution and final outputs
 * ------------------------------------------------------------------------- */
int main(int argc, char **argv)
{
    options(argc, argv);
    rng = C.seed;
    if (!C.clock)
        die("use --clock trigger");
    if (!icfile)
        initial_table();
    else {
        double H = C.H / 1000.;
        r200 = cbrt(G * C.M / (100 * H * H));
        rs = r200 / C.c;
    }
    grid_init();
    int n = random_pair ? C.n : C.n / 2;
    Particle *p = alloc(n, sizeof *p);
    /* T=tau_0_sim (paper Eq. 39). No 2*h conversion occurs here.
     * Random pairing uses T for each independent trigger. Antipodal mode
     * represents two particles per trajectory and uses T/ratefactor.
     */
    double T = C.tau;
    if (icfile)
        imported_particles(p, n, random_pair ? T : T / ratefactor);
    else
        init_particles(p, n, T / ratefactor);
    force_kick(p, n, 0);
    if (save_radial)
        radial_binary(p, n, "initial");
    int nr;
    double *rad = get_radii(&nr), *mean = alloc(nr, sizeof(double)),
           *prev = alloc(nr, sizeof(double)), *init = alloc(nr, sizeof(double));
    exact_masses(p, n, rad, nr, init);
    for (int j = 0; j < nr; j++)
        prev[j] = mass_at(rad[j]);
    FILE *diag = out_file("diagnostics");
    fprintf(
        diag,
        "t_Gyr,pair_events,heat_Msun_kms2,K_Msun_kms2,Udm_Msun_kms2,E_Msun_kms2,M05_Msun,M1_Msun,M200initial_Msun,maxv_kms,dt_omega_max,mean_kick_receipts\n");
    double t = C.tstart, heat = 0, avgstart = fmax(t, C.tend - C.avg), weight = 0,
           nextdiag = t + .25;
    uint64_t events = 0;
    double receipts = 0;
    diagnostics(diag, p, n, t, events, heat, receipts);
    fprintf(
        stderr,
        "N=%d (%d independent trajectories), pairing=%s, particle_weight=%.12g Msun, trigger T0=%.8g Gyr, dt=%.8g Gyr\n",
        C.n, n, random_pair ? "random" : "antipodal", mp, T, C.dt);
    FILE *sn = out_file("snapshots");
    fprintf(sn, "elapsed_Gyr,r_kpc,M_Msun\n");
    snapshot(sn, t, p, n);
    double targets[1000];
    int nt = snapshot_times(targets);
    int si = 0, ai = 0;
    double at = avgstart;
    if (avg_samples && fabs(t - at) < 1e-10) {
        radial_binary(p, n, "avg000");
        ai = 1;
        at = avgstart + (C.tend - avgstart) / (avg_samples - 1);
    }
    /* Global timestep; shorten a step to land on requested outputs. */
    while (t < C.tend) {
        while (si < nt && targets[si] <= t + 1e-10)
            si++;
        double dt = fmin(C.dt, C.tend - t);
        if (si < nt && targets[si] > t && targets[si] < t + dt)
            dt = targets[si] - t;
        if (avg_samples && ai < avg_samples && at > t && at < t + dt)
            dt = at - t;
        double end = t + dt;
        if (end <= t)
            break;
        /* Leapfrog: first gravitational half-kick, then position drift.
         * Antipodal mode splits the drift at each sampled trigger time,
         * with the opposite recoil of the partner implicit by symmetry.
         */
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < 3; j++)
                p[i].v[j] += .5 * dt * p[i].acc * p[i].x[j];
            double last = t;
            while (!random_pair && p[i].next <= end) {
                rng = p[i].state;
                double ev = p[i].next;
                double d = fmax(0, ev - last);
                for (int j = 0; j < 3; j++)
                    p[i].x[j] += K * d * p[i].v[j];
                /* Eq. 4: v_kick(t_e)=v_kick,0*(t_e/t0)^(1/7). */
                double u[3], kick = C.v0 * pow(ev / C.t0, 1. / 7.);
                direction(u);
                double dv2 = 0;
                for (int j = 0; j < 3; j++) {
                    double dv = kick * u[j];
                    dv2 += p[i].v[j] * dv + .5 * dv * dv;
                    p[i].v[j] += dv;
                }
                heat += p[i].w * dv2;
                events++;
                receipts += p[i].w;
                last = ev;
                p[i].next = next_event(ev, T / ratefactor);
                p[i].state = rng;
                if (p[i].next <= ev)
                    die("non-advancing event clock");
            }
            for (int j = 0; j < 3; j++)
                p[i].x[j] += K * (end - last) * p[i].v[j];
        }
        /* Rebuild monopole at new positions; second gravitational half-kick. */
        force_kick(p, n, .5 * dt);
        /* Random-mode decays are applied after KDK.
         * The kick magnitude uses the sampled event time t_e, even though
         * both velocity updates occur at the end of this gravity step.
         * Only the trigger's event clock advances; a partner may also
         * trigger independently. Build the position index at most once.
         */
        if (random_pair) {
            int built = 0;
            for (int i = 0; i < n; i++) {
                while (p[i].next <= end) {
                    rng = p[i].state;
                    double ev = p[i].next;
                    if (!built) {
                        recoil_build(p, n);
                        built = 1;
                    }
                    int j = recoil_partner(p, n, i);
                    double kick = C.v0 * pow(ev / C.t0, 1. / 7.);
                    double de = pair_kick(&p[i], &p[j], kick);
                    heat += mp * de;
                    events++;
                    receipts += 2 * mp;
                    p[i].next = next_event(ev, T);
                    p[i].state = rng;
                    if (p[i].next <= ev)
                        die("non-advancing event clock");
                }
            }
        }
        /* Trapezoidal time average of the mesh-interpolated M(<r), over
         * the final averaging window. Interpolate to its start if necessary.
         */
        if (C.avg > 0 && end >= avgstart) {
            double a = fmax(t, avgstart), w = end - a;
            for (int j = 0; j < nr; j++) {
                double m = mass_at(rad[j]), ma = prev[j] + (m - prev[j]) * (a - t) / dt;
                mean[j] += .5 * w * (ma + m);
                prev[j] = m;
            }
            weight += w;
        } else if (C.avg > 0)
            for (int j = 0; j < nr; j++)
                prev[j] = mass_at(rad[j]);
        t = end;
        if (avg_samples && ai < avg_samples && fabs(t - at) < 1e-9) {
            char label[64];
            snprintf(label, sizeof label, "avg%03d", ai);
            radial_binary(p, n, label);
            ai++;
            at = avgstart + (C.tend - avgstart) * ai / (avg_samples - 1);
        }
        if (si < nt && fabs(t - targets[si]) < 1e-9) {
            snapshot(sn, t, p, n);
            if (save_history) {
                char label[64];
                snprintf(label, sizeof label, "snap%03d", si + 1);
                radial_binary(p, n, label);
            }
            si++;
        }
        if (t >= nextdiag || t >= C.tend) {
            diagnostics(diag, p, n, t, events, heat, receipts);
            nextdiag += .25;
        }
    }
    if (avg_samples && ai != avg_samples) {
        die("missing average samples");
    }
    snapshot(sn, t, p, n);
    if (save_radial)
        radial_binary(p, n, "final");
    fclose(sn);
    fclose(diag);
    /* Initial/final masses are exact tracer counts; the averaged mass is
     * obtained from the mesh integral above (or final mass if no averaging).
     * DM-only circular speed: V_DM(r)=sqrt(G*M_DM(<r)/r).
     */
    FILE *prof = out_file("profile");
    fprintf(prof, "r_kpc,M_initial_Msun,M_final_Msun,M_avg_Msun,Vdm_avg_kms,Vdm_initial_kms\n");
    exact_masses(p, n, rad, nr, prev);
    for (int j = 0; j < nr; j++) {
        double final = prev[j], m = weight > 0 ? mean[j] / weight : final;
        fprintf(prof, "%.10g,%.10g,%.10g,%.10g,%.10g,%.10g\n", rad[j], init[j], final, m,
                sqrt(G * m / rad[j]), sqrt(G * init[j] / rad[j]));
    }
    fclose(prof);
    fprintf(stderr,
            "finished t=%.9g Gyr; pair_events=%llu; expected=%.6g; heat/mass=%.6g (km/s)^2\n", t,
            (unsigned long long)events,
            C.v0 > 0 ? (random_pair ? 1 : ratefactor) * n * C.t0 / T * log(C.tend / C.tstart) : 0,
            heat / mtot);
    if (random_pair) {
        recoil_report();
        fprintf(
            stderr,
            "recoil_direction=%s max_pair_sep_kpc=%.12g max_relative_dp=%.12g max_relative_dj=%.12g\n",
            central_kicks ? "central" : "isotropic", recoil_max_sep, recoil_max_dp_rel,
            recoil_max_dj_rel);
    }
    free(p);
    free(rad);
    free(mean);
    free(prev);
    free(init);
    free(edge);
    free(edge3);
    free(hist);
    free(cum);
    free(phiD);
    return 0;
}
