// The wall columns (docs/spec/wall_column.md): on every wall element a line of fine rows normal to
// the wall that solves the layer the cells cannot hold, and gives the cells its velocity and the
// wall stress. The functions of one column, one cell and one wall node, for the CPU and the GPU.
//
// They follow crates/lbm-wall/src/column.rs operation by operation within every row, so the
// three give the same bits. A step works out the change of the rows (spec 5.2).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "lbm_wall.h"
#include "platform.h"
#include "root.h"

namespace lbm {
namespace columns {

// The loop over the rows that follows stays one: several rows at a time on a GPU hold registers
// for which fewer columns are under way.
#ifdef __CUDA_ARCH__
#define LBM_ROWS _Pragma("unroll 1")
#else
#define LBM_ROWS
#endif

constexpr int VALUES = LBM_WALL_COMP_CELL_VALUES;
constexpr int BACK = LBM_WALL_COMP_CELL_BACK;
constexpr uint32_t NONE = LBM_WALL_COLUMN_NONE;
constexpr int FRAME = LBM_WALL_COLUMN_FRAME;
constexpr int SIDE = LBM_WALL_COLUMN_SIDE;
constexpr int SHARE = LBM_WALL_COLUMN_SHARE;

// The sites a device works on (the table's `ring`): those that give its cells their velocity,
// with those solved for them, with those of which it only needs the old rows.
constexpr int RING_GIVE = 1;
constexpr int RING_SOLVE = 2;

// A device's columns: the table and the state, in the memory of the device. The rows of a site
// lie one after the other on the CPU and the sites of a row on the GPU: entry (s, j) of an array
// of sites is at s * site + j * line.
struct View {
    lbm_wall_columns_table t;
    double* values = nullptr; // [n_cells][6]
    double* rows = nullptr;  // [n_sites][3 K]: the two components of the velocity, nu~
    double* change = nullptr; // [n_sites][3 K]
    double* air = nullptr;    // [n_sites][2 K]: density, pressure rise away from a bent wall
    double* mu_w = nullptr;   // [n_sites] dynamic viscosity at the wall
    double* got = nullptr;    // [shares][4], from share got_first on
    double* back = nullptr;   // [n_under][4]
    double* left = nullptr;   // [n_sites][3]
    double* stress = nullptr; // [n_walls][4]: tau, direction
    int64_t site = 0, air_site = 0, line = 1;
    uint32_t got_first = 0;
};

// ------------------------------------------------------------------ numbers

LBM_HD LBM_INLINE double dot(const double* a, const double* b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

// Turns v, tangent at n, into a tangent vector at m (the smallest rotation).
LBM_HD LBM_INLINE void turn(const double* v, const double* n, const double* m, double* out) {
    const double f = dot(v, m) / (1.0 + dot(n, m));
    for (int a = 0; a < 3; ++a) out[a] = v[a] - f * (n[a] + m[a]);
}

// Constants of the Spalart-Allmaras model (lbm/sa.h), and 65^(1/6).
constexpr double C3 = (7.1 * 7.1 * 7.1);
constexpr double C_B1 = 0.1355;
constexpr double C_B2 = 0.622;
constexpr double C_W2 = 0.3;
constexpr double C_W36 = 64.0;
constexpr double C_2 = 0.7;
constexpr double C_3 = 0.9;
constexpr double K2 = (1.0 / (0.41 * 0.41));
constexpr double C_W1 = (0.1355 / (0.41 * 0.41) + (1.0 + 0.622) / (2.0 / 3.0));
constexpr double KC = (0.5 / (2.0 / 3.0));
constexpr double SIXTH = 2.0051747451504216;

// Kinematic viscosity.
LBM_HD LBM_INLINE double viscosity(const lbm_wall_columns_table& t, double rho, double theta) {
    if (t.law == 0) return t.nu;
    if (t.law == 1) return t.nu / rho;
    const double r = theta / t.theta_ref;
    return t.nu * r * sqrt(r) * t.one_s / (r + t.suth) / rho;
}

// Metric of a bent wall at height y: cof(I + y S), the determinant and its inverse.
struct Metric {
    double c[4];
    double det, one;
};

LBM_HD LBM_INLINE Metric metric(const double* b, double y) {
    Metric m;
    const double a = 1.0 + y * b[0], d = 1.0 + y * b[3];
    const double p = y * b[1], q = y * b[2];
    const double j = a * d - p * q;
    m.c[0] = d;
    m.c[1] = -q;
    m.c[2] = -p;
    m.c[3] = a;
    m.det = j > 0.1 ? j : 0.1;
    m.one = 1.0 / m.det;
    return m;
}

// What the wall's bend makes of the velocity: S (I + y S)^-1 u.
LBM_HD LBM_INLINE void bent(const double* b, const Metric& m, double u, double v, double* out) {
    const double w0 = (m.c[0] * u + m.c[2] * v) * m.one;
    const double w1 = (m.c[1] * u + m.c[3] * v) * m.one;
    out[0] = b[0] * w0 + b[1] * w1;
    out[1] = b[2] * w0 + b[3] * w1;
}

// ------------------------------------------------------------------ places

// Row k of component a of site s.
LBM_HD LBM_INLINE double& row(const View& c, int64_t s, int a, int k) {
    return c.rows[s * c.site + (a * c.t.n_rows + k) * c.line];
}
LBM_HD LBM_INLINE double& change(const View& c, int64_t s, int a, int k) {
    return c.change[s * c.site + (a * c.t.n_rows + k) * c.line];
}
// Density (a = 0) and pressure rise (a = 1).
LBM_HD LBM_INLINE double& air(const View& c, int64_t s, int a, int k) {
    return c.air[s * c.air_site + (a * c.t.n_rows + k) * c.line];
}

LBM_HD LBM_INLINE bool within(const View& c, int64_t s, int ring) {
    return !c.t.ring || c.t.ring[s] <= ring;
}

// Lines of the rows' grid.
LBM_HD LBM_INLINE const double* grid(const View& c, int line) {
    return c.t.grid + line * c.t.n_rows;
}
enum { Y = 0, STEP = 1, BELOW = 2, ABOVE = 3, MIDDLE = 4, SQUARE = 5 };

// Velocity, nu~, density and temperature at the top of a column.
struct Top {
    double u[2];
    double nt, rho, theta;
};

LBM_HD LBM_INLINE Top top_of(const View& c, int64_t s) {
    const double* f = c.t.frame + FRAME * s;
    Top r = {{0.0, 0.0}, 0.0, 0.0, 0.0};
    for (uint32_t i = c.t.top_start[s]; i < c.t.top_start[s + 1]; ++i) {
        const double* q = c.values + (int64_t)VALUES * c.t.top_cell[i];
        const double w = c.t.top_w[i];
        r.u[0] += w * dot(q + 1, f + 3);
        r.u[1] += w * dot(q + 1, f + 6);
        r.nt += w * q[5];
        r.rho += w * (1.0 + q[0]);
        r.theta += w * q[4];
    }
    return r;
}

// A cell under the columns: its velocity along the wall into z; its mass.
LBM_HD LBM_INLINE double mass(const double* under, const double* v) {
    return under[3] * (1.0 + v[0]);
}
LBM_HD LBM_INLINE double along(const double* under, const double* v, double* z) {
    const double f = dot(v + 1, under);
    for (int a = 0; a < 3; ++a) z[a] = v[1 + a] - f * under[a];
    return mass(under, v);
}

// What a neighbour (rows o) holds more than the site (rows s), in the site's frame.
LBM_HD LBM_INLINE void beside(const double* r, const double* o, const double* s, double* out) {
    const double p = o[0], q = o[1];
    out[0] = o[0] - s[0] + (r[0] * p + r[1] * q);
    out[1] = o[1] - s[1] + (r[2] * p + r[3] * q);
    out[2] = o[2] - s[2];
}

// ------------------------------------------------------------------ the start

// The velocity of the top on every row off the wall and the nu~ of the stream.
LBM_HD LBM_INLINE void start_site(const View& c, int64_t s) {
    const Top top = top_of(c, s);
    const double nt = c.t.stream * viscosity(c.t, top.rho, top.theta);
    for (int a = 0; a < 3; ++a) row(c, s, a, 0) = 0.0;
    for (int k = 1; k < c.t.n_rows; ++k) {
        row(c, s, 0, k) = top.u[0];
        row(c, s, 1, k) = top.u[1];
        row(c, s, 2, k) = nt;
    }
}

// ------------------------------------------------------------------ density of the rows

// The temperature across the layer has the total enthalpy of the top with the recovery factor
// of the wall law, the pressure is that of the top; and the pressure rise away from a bent wall.
LBM_HD LBM_INLINE void air_site(const View& c, int64_t s) {
    const int n = c.t.n_rows;
    const Top top = top_of(c, s);
    const double* b = c.t.frame + FRAME * s + 9;
    const double ul = row(c, s, 0, n - 1), vl = row(c, s, 1, n - 1);
    const double most = ul * ul + vl * vl;
    double sum = 0.0, last = 0.0;
    for (int k = 0; k < n; ++k) {
        const double u = row(c, s, 0, k), v = row(c, s, 1, k);
        const double rho = top.rho * top.theta / (top.theta + c.t.half * (most - u * u - v * v));
        air(c, s, 0, k) = rho;
        double w[2];
        bent(b, metric(b, grid(c, Y)[k]), u, v, w);
        const double x = rho * (u * w[0] + v * w[1]);
        sum += 0.5 * (x + last) * grid(c, STEP)[k];
        air(c, s, 1, k) = sum;
        last = x;
    }
}

// ------------------------------------------------------------------ the step of a column

// Lines of scratch of a column.
enum Line {
    L_U, L_V, L_T,    // the own rows
    L_DU, L_DV, L_DT, // their steps to the next row
    L_GU, L_GV, L_GT, // what the exchange and the sources change
    L_OFF,            // velocity off the wall
    L_REST,           // the part of the exchange that is implicit
    L_NU,
    L_HM,             // half of the inverse distance and mass of a row
    L_R0, L_R1, L_R2, // what a unit of acceleration drives
    L_NOW,            // nu~ of the iteration
    L_UP, L_PIV,      // the solve
    L_D0, L_D1, L_D2, L_D3, L_D4,
    L_PART,           // weights of the rows in the momentum of the cells
    LINES
};
// Numbers of L_PART behind the rows: what the cells have more than them (momentum()), and the
// acceleration.
constexpr int EXTRA = 4;

// Where the columns of a launch go through their rows together, the sites of a row lie one after
// the other on a GPU; where each column goes to rows of its own (the cells under it), what one
// column reads does: `part`, the line L_PART, and all lines of give_site().
struct Scratch {
    double* p;
    int64_t line, row; // from one line to the next, from one row to the next
    double* part;
    LBM_HD LBM_INLINE double& at(int l, int k) const { return p[l * line + k * row]; }
};

// The step of a column in parts, on a GPU a kernel each (one for all of them would hold so many
// registers that few columns are under way): exchange_rows(), momentum(), ITERATIONS times
// velocity_site() and change_site(), and wall_viscosity().

// The exchange along the wall, the velocity off it and the sources of every row.
LBM_HD LBM_INLINE void exchange_rows(const View& c, int64_t s, const Scratch& x) {
    const Top top = top_of(c, s);
    const int n = c.t.n_rows, last = n - 1;
    const double* b = c.t.frame + FRAME * s + 9;
    const uint32_t s0 = c.t.side_start[s], s1 = c.t.side_start[s + 1];
    const double ul = row(c, s, 0, last), vl = row(c, s, 1, last);
    const double tl = row(c, s, 2, last), rl = air(c, s, 0, last);
    const double ful = rl * ul, fvl = rl * vl;
    const double most = ul * ul + vl * vl;
    double jv = 0.0, before = 0.0;
    double own[3];
    for (int a = 0; a < 3; ++a) own[a] = row(c, s, a, 0);
    for (int k = 0; k < n; ++k) {
        const double u = own[0], v = own[1], t = own[2];
        x.at(L_U, k) = u;
        x.at(L_V, k) = v;
        x.at(L_T, k) = x.at(L_NOW, k) = t;
        double next[3] = {0.0, 0.0, 0.0};
        if (k < last) {
            for (int a = 0; a < 3; ++a) {
                next[a] = row(c, s, a, k + 1);
                x.at(L_DU + a, k) = next[a] - own[a];
            }
        }
        const double rho = air(c, s, 0, k), rise = air(c, s, 1, k);
        const Metric m = metric(b, grid(c, Y)[k]);
        const double light = 1.0 / rho;
        const double per = light * m.one;
        const double fu = rho * u, fv = rho * v;
        double rate = 0.0, gu = 0.0, gv = 0.0, gt = 0.0, div = 0.0, pu = 0.0, pv = 0.0;
        for (uint32_t i = s0; i < s1; ++i) {
            const double* e = c.t.side + (int64_t)SIDE * i;
            const uint32_t o = c.t.side_site[i];
            const double w0 = m.c[0] * e[0] + m.c[1] * e[1], w1 = m.c[2] * e[0] + m.c[3] * e[1];
            if (o == NONE) {
                // where the wall ends the stream at the top of the column comes in
                const double f = 0.5 * ((fu + ful) * w0 + (fv + fvl) * w1) * per;
                const double g = f < 0.0 ? -f : 0.0;
                rate += g;
                gu += g * (ul - u);
                gv += g * (vl - v);
                gt += g * (tl - t);
                continue;
            }
            const double other[3] = {row(c, o, 0, k), row(c, o, 1, k), row(c, o, 2, k)};
            double d[3];
            beside(e + 4, other, own, d);
            const double ro = air(c, o, 0, k);
            const double fa = ro * (u + d[0]), fb = ro * (v + d[1]);
            const double f = 0.5 * ((fu + fa) * w0 + (fv + fb) * w1) * per;
            const double g = f < 0.0 ? -f : 0.0;
            rate += g;
            gu += g * d[0];
            gv += g * d[1];
            gt += g * d[2];
            // gradients at this height: the inverse metric (cofactors, transposed) on those at
            // the wall
            const double d0 = (m.c[0] * e[2] + m.c[2] * e[3]) * m.one;
            const double d1 = (m.c[1] * e[2] + m.c[3] * e[3]) * m.one;
            div += d0 * (fa - fu) + d1 * (fb - fv);
            const double p = air(c, o, 1, k) - rise;
            pu += p * d0;
            pv += p * d1;
        }
        const double out = div * m.det;
        jv -= 0.5 * (out + before) * grid(c, STEP)[k];
        before = out;
        const double off = jv * per;
        // the part of the exchange that stays explicit; what is above a Courant number of one has
        // the new value implicit
        const double keep = rate < 1.0 ? rate : 1.0;
        double w[2];
        bent(b, m, u, v, w);
        x.at(L_GU, k) = gu - off * w[0] - pu * light;
        x.at(L_GV, k) = gv - off * w[1] - pv * light;
        x.at(L_GT, k) = gt;
        x.at(L_OFF, k) = off;
        x.at(L_REST, k) = rate - keep;
        x.at(L_NU, k) = viscosity(c.t, rho, top.theta + c.t.half * (most - u * u - v * v));
        x.at(L_HM, k) = 0.5 * grid(c, MIDDLE)[k] * light;
        // the drive is heavier in light fluid, and along the bent wall's own lines
        const double l = rl * light * m.one;
        x.at(L_R0, k) = l * m.c[0];
        x.at(L_R1, k) = l * 0.5 * (m.c[1] + m.c[2]);
        x.at(L_R2, k) = l * m.c[3];
        for (int a = 0; a < 3; ++a) own[a] = next[a];
    }
}

// Weights L_PART of the rows in the momentum of the cells under the column, and behind them how
// much more of it the cells have than the rows, both over the velocity of the old top.
LBM_HD LBM_INLINE void momentum(const View& c, int64_t s, const Scratch& x) {
    const int n = c.t.n_rows;
    double* want = x.part + n;
    const double* f = c.t.frame + FRAME * s;
    const double ul = x.at(L_U, n - 1), vl = x.at(L_V, n - 1);
    double top3[3], have[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < 3; ++a) top3[a] = ul * f[3 + a] + vl * f[6 + a];
    for (int k = 0; k < n; ++k) x.part[k] = 0.0;
    for (uint32_t i = c.t.share_start[s]; i < c.t.share_start[s + 1]; ++i) {
        const uint32_t cell = c.t.share_cell[i];
        double z[3];
        const double w = c.t.share[SHARE * (int64_t)i] *
                        along(c.t.under + 4 * (int64_t)cell, c.values + (int64_t)VALUES * cell, z);
        for (int a = 0; a < 3; ++a) have[a] += w * (z[a] - top3[a]);
        const uint32_t w0 = c.t.weight_start[cell], nw = c.t.weight_start[cell + 1] - w0;
        const int k0 = (int)c.t.first_row[cell];
        for (uint32_t j = 0; j < nw; ++j) x.part[k0 + (int)j] += w * c.t.weights[w0 + j];
    }
    want[0] = dot(have, f + 3);
    want[1] = dot(have, f + 6);
    for (int k = n - 1; k >= 0; --k) {
        const double p = x.part[k];
        want[0] -= p * (x.at(L_U, k) - ul);
        want[1] -= p * (x.at(L_V, k) - vl);
    }
}

// Viscosity times density with that of the turbulence.
LBM_HD LBM_INLINE double friction(double rho, double nu, double t) {
    const double chi = t / nu;
    const double q = chi * chi * chi;
    return rho * (nu + t * (q / (q + C3)));
}

// The change of the velocity of every row, up to the acceleration: the lines L_D0 and L_D1 for
// none, L_D2 to L_D4 for a unit of it; and their momentum m.
LBM_HD LBM_INLINE void solve_velocity(const View& c, int64_t s, const Scratch& x,
                                      const double* ends, double* m) {
    const int n = c.t.n_rows, last = n - 1;
    constexpr int R = 5;
    double piv = 1.0 / 1.0, up = 0.0, q[R];
    for (int r = 0; r < R; ++r) {
        q[r] = 0.0;
        x.at(L_D0 + r, 0) = 0.0;
    }
    x.at(L_PIV, 0) = piv;
    x.at(L_UP, 0) = up;
    double m0 = friction(air(c, s, 0, 0), x.at(L_NU, 0), x.at(L_NOW, 0));
    double m1 = friction(air(c, s, 0, 1), x.at(L_NU, 1), x.at(L_NOW, 1));
    LBM_ROWS
    for (int k = 1; k < n; ++k) {
        double a = 0.0, di = 1.0, cc = 0.0, d[R] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (k < last) {
            const double m2 = friction(air(c, s, 0, k + 1), x.at(L_NU, k + 1), x.at(L_NOW, k + 1));
            const double o = x.at(L_OFF, k), hm = x.at(L_HM, k);
            const double below = grid(c, BELOW)[k], above = grid(c, ABOVE)[k];
            const double oa = o > 0.0 ? o : 0.0;
            const double oc = oa - o;
            a = -(m1 + m0) * (below * hm) - oa * below;
            cc = -(m1 + m2) * (above * hm) - oc * above;
            di = 1.0 - a - cc + x.at(L_REST, k);
            d[0] = x.at(L_GU, k) + a * x.at(L_DU, k - 1) - cc * x.at(L_DU, k);
            d[1] = x.at(L_GV, k) + a * x.at(L_DV, k - 1) - cc * x.at(L_DV, k);
            d[2] = x.at(L_R0, k);
            d[3] = x.at(L_R1, k);
            d[4] = x.at(L_R2, k);
            m0 = m1;
            m1 = m2;
        } else {
            d[0] = ends[0];
            d[1] = ends[1];
        }
        const double w = a * piv;
        piv = 1.0 / (di - w * up);
        up = cc;
        for (int r = 0; r < R; ++r) {
            q[r] = d[r] - w * q[r];
            x.at(L_D0 + r, k) = q[r];
        }
        x.at(L_PIV, k) = piv;
        x.at(L_UP, k) = up;
    }
    for (int r = 0; r < R; ++r) {
        q[r] *= piv;
        x.at(L_D0 + r, last) = q[r];
        m[r] = 0.0;
        m[r] += x.part[last] * q[r];
    }
    LBM_ROWS
    for (int k = last - 1; k >= 0; --k) {
        const double b = x.at(L_PIV, k), u = x.at(L_UP, k), p = x.part[k];
        for (int r = 0; r < R; ++r) {
            q[r] = (x.at(L_D0 + r, k) - u * q[r]) * b;
            x.at(L_D0 + r, k) = q[r];
            m[r] += p * q[r];
        }
    }
}

// Production and destruction of nu~ in a row (lbm/sa.h): the source and the part of the
// destruction that goes to the diagonal.
LBM_HD LBM_INLINE void turbulence(double du, double dv, double middle, double y2, double nu,
                                  double own, double* src, double* dia) {
    const double g0 = du * (0.5 * middle), g1 = dv * (0.5 * middle);
    const double om = sqrt(g0 * g0 + g1 * g1);
    const double chi = own / nu;
    const double q = chi * chi * chi;
    // f_v2 with f_v1 = q / (q + c)
    const double bar = own * (1.0 - chi * (q + C3) / (q + C3 + chi * q)) * (K2 * y2);
    const double st = bar >= -C_2 * om
                         ? om + bar
                         : om + om * (C_2 * C_2 * om + C_3 * bar) / ((C_3 - 2.0 * C_2) * om - bar);
    const double r0 = own * (K2 * y2) / st;
    const double r = r0 < 10.0 ? r0 : 10.0;
    const double r2 = r * r;
    const double g = r + C_W2 * (r2 * r2 * r2 - r);
    const double g2 = g * g;
    const double fw = g * (SIXTH * inverse_sixth_root(g2 * g2 * g2 + C_W36));
    const double out = C_W1 * fw * own * y2;
    *src = C_B1 * st * own + out * own;
    *dia = 2.0 * out;
}

// The change of the velocity with the acceleration, and the change of nu~ with its production
// at that velocity, into `change`; L_NOW takes the new nu~.
LBM_HD LBM_INLINE void solve_turbulence(const View& c, int64_t s, const Scratch& x,
                                        const double* acc, double end) {
    const int n = c.t.n_rows, last = n - 1;
    // velocity of rows k - 1 and k, and what rows k - 1 and k give the diffusion
    double u[3], v[3], far[3];
    auto take = [&](int k, int i) {
        const double d2 = x.at(L_D2, k), d3 = x.at(L_D3, k), d4 = x.at(L_D4, k);
        const double du = x.at(L_D0, k) + acc[0] * d2 + acc[1] * d3;
        const double dv = x.at(L_D1, k) + acc[0] * d3 + acc[1] * d4;
        change(c, s, 0, k) = du;
        change(c, s, 1, k) = dv;
        u[i] = x.at(L_U, k) + du;
        v[i] = x.at(L_V, k) + dv;
        far[i] = x.at(L_NU, k) + (1.0 + C_B2) * x.at(L_NOW, k);
    };
    take(0, 0);
    take(1, 1);
    double piv = 1.0 / 1.0, up = 0.0, q = 0.0;
    x.at(L_PIV, 0) = piv;
    x.at(L_UP, 0) = up;
    change(c, s, 2, 0) = q;
    LBM_ROWS
    for (int k = 1; k < n; ++k) {
        double a = 0.0, di = 1.0, cc = 0.0, e = end;
        if (k < last) {
            take(k + 1, 2);
            const double nu = x.at(L_NU, k), own = x.at(L_NOW, k), middle = grid(c, MIDDLE)[k];
            double src, dia;
            turbulence(u[2] - u[0], v[2] - v[0], middle, grid(c, SQUARE)[k], nu, own, &src, &dia);
            const double o = x.at(L_OFF, k);
            const double below = grid(c, BELOW)[k], above = grid(c, ABOVE)[k];
            const double oa = o > 0.0 ? o : 0.0;
            const double oc = oa - o;
            const double mid = nu + (1.0 - C_B2) * own;
            a = -(mid + far[0]) * (KC * below * middle) - oa * below;
            cc = -(mid + far[2]) * (KC * above * middle) - oc * above;
            di = 1.0 - a - cc + x.at(L_REST, k) + dia;
            e = x.at(L_GT, k) + (src - dia * x.at(L_T, k)) + a * x.at(L_DT, k - 1) -
                cc * x.at(L_DT, k);
            for (int i = 0; i < 2; ++i) {
                u[i] = u[i + 1];
                v[i] = v[i + 1];
                far[i] = far[i + 1];
            }
        }
        const double w = a * piv;
        piv = 1.0 / (di - w * up);
        up = cc;
        q = e - w * q;
        change(c, s, 2, k) = q;
        x.at(L_PIV, k) = piv;
        x.at(L_UP, k) = up;
    }
    q *= piv;
    LBM_ROWS
    for (int k = last; k >= 0; --k) {
        if (k < last) q = (change(c, s, 2, k) - x.at(L_UP, k) * q) * x.at(L_PIV, k);
        change(c, s, 2, k) = q;
        const double t = x.at(L_T, k) + q;
        x.at(L_NOW, k) = t > 0.0 ? t : 0.0;
    }
}

// The step is solved twice, the second time with the nu~ the first one found (L_NOW).
constexpr int ITERATIONS = 2;

// The velocity of the step up to the acceleration, and the acceleration that gives the cells'
// momentum.
LBM_HD LBM_INLINE void velocity_site(const View& c, int64_t s, const Scratch& x) {
    const int n = c.t.n_rows, last = n - 1;
    const Top top = top_of(c, s);
    const double ends[2] = {top.u[0] - row(c, s, 0, last),
                           top.u[1] - row(c, s, 1, last)};
    double m[5];
    solve_velocity(c, s, x, ends, m);
    const double* want = x.part + n;
    double* acc = x.part + n + 2;
    const double p0 = want[0] - m[0], p1 = want[1] - m[1];
    const double w = m[2] * m[4] - m[3] * m[3];
    acc[0] = w > 0.0 ? (m[4] * p0 - m[3] * p1) / w : 0.0;
    acc[1] = w > 0.0 ? (m[2] * p1 - m[3] * p0) / w : 0.0;
}

// What the rows change by into `change`.
LBM_HD LBM_INLINE void change_site(const View& c, int64_t s, const Scratch& x) {
    const int n = c.t.n_rows;
    const double acc[2] = {x.part[n + 2], x.part[n + 3]};
    const double end = top_of(c, s).nt - row(c, s, 2, n - 1);
    solve_turbulence(c, s, x, acc, end);
}

// The viscosity at the wall, where the temperature has the total enthalpy of the top.
LBM_HD LBM_INLINE void wall_viscosity(const View& c, int64_t s) {
    const Top top = top_of(c, s);
    const double h = top.theta + c.t.half * (top.u[0] * top.u[0] + top.u[1] * top.u[1]);
    const double r = top.rho * top.theta / h;
    c.mu_w[s] = r * viscosity(c.t, r, h);
}

// The rows after the step.
LBM_HD LBM_INLINE void rows_site(const View& c, int64_t s) {
    for (int k = 0; k < c.t.n_rows; ++k) {
        row(c, s, 0, k) += change(c, s, 0, k);
        row(c, s, 1, k) += change(c, s, 1, k);
        const double t = row(c, s, 2, k) + change(c, s, 2, k);
        row(c, s, 2, k) = t > 0.0 ? t : 0.0;
    }
}

// ------------------------------------------------------------------ the wall stress

// Wall stress of site s.
LBM_HD LBM_INLINE void stress_vector(const View& c, int64_t s, double* out) {
    const double* f = c.t.frame + FRAME * s;
    const double y1 = grid(c, Y)[1], mu = c.mu_w[s];
    const double f0 = mu * row(c, s, 0, 1) / y1, f1 = mu * row(c, s, 1, 1) / y1;
    for (int a = 0; a < 3; ++a) out[a] = f0 * f[3 + a] + f1 * f[6 + a];
}

// Of wall node i: of its own site, or of the sites near its cell.
LBM_HD LBM_INLINE void stress_wall(const View& c, int64_t i) {
    double v[3] = {0.0, 0.0, 0.0};
    if (c.t.wall_site[i] != NONE) {
        stress_vector(c, c.t.wall_site[i], v);
    } else {
        const uint32_t cell = c.t.wall_cell[i];
        for (uint32_t j = c.t.entry_start[cell]; j < c.t.entry_start[cell + 1]; ++j) {
            const double w = c.t.share[SHARE * (int64_t)c.t.entry_share[j]];
            double t[3];
            stress_vector(c, c.t.entry_site[j], t);
            for (int a = 0; a < 3; ++a) v[a] += w * t[a];
        }
    }
    double* out = c.stress + 4 * i;
    const double l = sqrt(dot(v, v));
    if (l > 0.0) {
        out[0] = l;
        for (int a = 0; a < 3; ++a) out[1 + a] = v[a] / l;
    } else {
        out[0] = 0.0;
        out[1] = 1.0;
        out[2] = out[3] = 0.0;
    }
}

// ------------------------------------------------------------------ what the cells get

// Lines of scratch of what column s gives: its velocity (over that of the top), its nu~ and their
// gradients along the wall.
constexpr int GIVE_LINES = 9;

LBM_HD LBM_INLINE void give_rows(const View& c, int64_t s, const Scratch& w) {
    const int n = c.t.n_rows;
    const double top[2] = {row(c, s, 0, n - 1), row(c, s, 1, n - 1)};
    const uint32_t s0 = c.t.side_start[s], s1 = c.t.side_start[s + 1];
    for (int k = 0; k < n; ++k) {
        const double own[3] = {row(c, s, 0, k), row(c, s, 1, k), row(c, s, 2, k)};
        double g[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (uint32_t i = s0; i < s1; ++i) {
            const uint32_t o = c.t.side_site[i];
            if (o == NONE) continue;
            const double* e = c.t.side + (int64_t)SIDE * i;
            const double other[3] = {row(c, o, 0, k), row(c, o, 1, k), row(c, o, 2, k)};
            double d[3];
            beside(e + 4, other, own, d);
            for (int a = 0; a < 3; ++a) {
                g[a] += e[2] * d[a];
                g[3 + a] += e[3] * d[a];
            }
        }
        w.at(0, k) = own[0] - top[0];
        w.at(1, k) = own[1] - top[1];
        w.at(2, k) = own[2];
        for (int a = 0; a < 6; ++a) w.at(3 + a, k) = g[a];
    }
}

// What column s gives the cells of its shares `first`, `first + every`, ..., before the weight of
// the share: the velocity (turned to the wall of the cell) over the cell's, and nu~.
LBM_HD LBM_INLINE void give_cells(const View& c, int64_t s, const Scratch& w, uint32_t first,
                                  uint32_t every) {
    const int n = c.t.n_rows;
    const double top[2] = {row(c, s, 0, n - 1), row(c, s, 1, n - 1)};
    const double* f = c.t.frame + FRAME * s;
    for (uint32_t i = c.t.share_start[s] + first; i < c.t.share_start[s + 1]; i += every) {
        const uint32_t cell = c.t.share_cell[i];
        const double* q = c.t.share + SHARE * (int64_t)i;
        // half of the gradient: the weights are exact for linear functions and this takes their
        // second-order error away
        const double e0 = 0.5 * q[1], e1 = 0.5 * q[2];
        const uint32_t w0 = c.t.weight_start[cell], nw = c.t.weight_start[cell + 1] - w0;
        const int k0 = (int)c.t.first_row[cell];
        double o[3] = {0.0, 0.0, 0.0};
        for (uint32_t j = 0; j < nw; ++j) {
            const double m = c.t.weights[w0 + j];
            const int k = k0 + (int)j;
            for (int a = 0; a < 3; ++a) {
                o[a] += m * (w.at(a, k) + (w.at(3 + a, k) * e0 + w.at(6 + a, k) * e1));
            }
        }
        const double u = o[0] + top[0], v = o[1] + top[1];
        double x[3], y[3], z[3];
        for (int a = 0; a < 3; ++a) x[a] = u * f[3 + a] + v * f[6 + a];
        const double* under = c.t.under + 4 * (int64_t)cell;
        turn(x, f, under, y);
        along(under, c.values + (int64_t)VALUES * cell, z);
        double* got = c.got + 4 * (int64_t)(i - c.got_first);
        for (int a = 0; a < 3; ++a) got[a] = y[a] - z[a];
        got[3] = o[2];
    }
}

// Adds to cell i what the shares [begin, end) give it (`back` starts at zero).
LBM_HD LBM_INLINE void back_cell(const View& c, int64_t i, uint32_t begin, uint32_t end) {
    double* back = c.back + BACK * i;
    double v[BACK];
    for (int r = 0; r < BACK; ++r) v[r] = back[r];
    for (uint32_t j = c.t.entry_start[i]; j < c.t.entry_start[i + 1]; ++j) {
        const uint32_t k = c.t.entry_share[j];
        if (k < begin || k >= end) continue;
        const double w = c.t.share[SHARE * (int64_t)k];
        const double* g = c.got + 4 * (int64_t)(k - c.got_first);
        for (int r = 0; r < BACK; ++r) v[r] += w * g[r];
    }
    for (int r = 0; r < BACK; ++r) back[r] = v[r];
}

// The momentum that would be added under column s, per mass.
LBM_HD LBM_INLINE void left_site(const View& c, int64_t s) {
    double p[3] = {0.0, 0.0, 0.0}, sum = 0.0;
    for (uint32_t i = c.t.share_start[s]; i < c.t.share_start[s + 1]; ++i) {
        const int64_t cell = c.t.share_cell[i];
        const double w = c.t.share[SHARE * (int64_t)i] *
                        mass(c.t.under + 4 * cell, c.values + VALUES * cell);
        for (int a = 0; a < 3; ++a) p[a] += w * c.back[BACK * cell + a];
        sum += w;
    }
    for (int a = 0; a < 3; ++a) c.left[3 * s + a] = sum > 0.0 ? p[a] / sum : 0.0;
}

// It goes back evenly over the cells of each column.
LBM_HD LBM_INLINE void even_cell(const View& c, int64_t i) {
    double v[3] = {0.0, 0.0, 0.0};
    for (uint32_t j = c.t.entry_start[i]; j < c.t.entry_start[i + 1]; ++j) {
        const double w = c.t.share[SHARE * (int64_t)c.t.entry_share[j]];
        const double* l = c.left + 3 * (int64_t)c.t.entry_site[j];
        for (int a = 0; a < 3; ++a) v[a] += w * l[a];
    }
    const double* n = c.t.under + 4 * i;
    const double f = dot(v, n);
    double* back = c.back + BACK * i;
    for (int a = 0; a < 3; ++a) back[a] -= v[a] - f * n[a];
    back[3] = back[3] > 0.0 ? back[3] : 0.0;
}

} // namespace columns
} // namespace lbm
