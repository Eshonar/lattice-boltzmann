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
#include "sst.h"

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
// Numbers of a share in `got`.
constexpr int GOT = BACK;
// The inverse of the share of the top's stream that a row of the layer lacks at least: the layer
// ends where the velocity is within 1 % of the stream outside it (docs/spec/wall_column.md 4.2).
constexpr double LAYER_STEEP = 100.0;
// The line of the layer holds one number h within 0..2 per row (layer_rows()). How much of the
// row keeps its own equation is h up to 1 (own_of()), and how much of it the cells get back and
// count in their momentum is what h has over 1 (fed_of()): the two steps of the layer's edge do
// not overlap (docs/spec/wall_column.md 4.2).
LBM_HD LBM_INLINE double fed_of(double h) { return h > 1.0 ? h - 1.0 : 0.0; }
LBM_HD LBM_INLINE double own_of(double h) { return h < 1.0 ? h : 1.0; }

// The turbulence model of the rows, and the lines of the state of a site: the two components of
// the velocity and nu~, or k and omega (docs/spec/turbulence.md 14.5).
constexpr int SA = LBM_WALL_COLUMN_SA;
constexpr int SST = LBM_WALL_COLUMN_SST;
LBM_HD LBM_INLINE int state_lines(const lbm_wall_columns_table& t) {
    return t.model == SST ? 4 : 3;
}

// The sites a device works on (the table's `ring`): those that give its cells their velocity,
// with those solved for them, with those of which it only needs the old rows.
constexpr int RING_GIVE = 1;
constexpr int RING_SOLVE = 2;

// A device's columns: the table and the state, in the memory of the device. The rows of a site
// lie one after the other on the CPU and the sites of a row on the GPU: entry (s, j) of an array
// of sites is at s * site + j * line.
struct View {
    lbm_wall_columns_table t;
    double* values = nullptr; // [n_cells][7]
    double* rows = nullptr;  // [n_sites][3 K]: the two components of the velocity, nu~; [4 K]
                             // with k and omega
    double* change = nullptr; // as rows
    double* air = nullptr;    // [n_sites][2 K]: density, pressure rise away from a bent wall
    double* mu_w = nullptr;   // [n_sites] dynamic viscosity at the wall
    double* got = nullptr;    // [shares][5], from share got_first on
    double* back = nullptr;   // [n_under][5]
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

// Velocity, nu~ (or k and omega), density and temperature at the top of a column.
struct Top {
    double u[2];
    double nt, nw, rho, theta;
};

LBM_HD LBM_INLINE Top top_of(const View& c, int64_t s) {
    const double* f = c.t.frame + FRAME * s;
    Top r = {{0.0, 0.0}, 0.0, 0.0, 0.0, 0.0};
    for (uint32_t i = c.t.top_start[s]; i < c.t.top_start[s + 1]; ++i) {
        const double* q = c.values + (int64_t)VALUES * c.t.top_cell[i];
        const double w = c.t.top_w[i];
        r.u[0] += w * dot(q + 1, f + 3);
        r.u[1] += w * dot(q + 1, f + 6);
        r.nt += w * q[5];
        r.nw += w * q[6];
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

// What a neighbour (rows o) holds more than the site (rows s), in the site's frame; `lines`
// numbers.
LBM_HD LBM_INLINE void beside(const double* r, const double* o, const double* s, double* out,
                              int lines) {
    const double p = o[0], q = o[1];
    out[0] = o[0] - s[0] + (r[0] * p + r[1] * q);
    out[1] = o[1] - s[1] + (r[2] * p + r[3] * q);
    for (int a = 2; a < lines; ++a) out[a] = o[a] - s[a];
}

// ------------------------------------------------------------------ the start

// The velocity of the top on every row off the wall and the nu~ of the stream. With the k-omega
// SST model the rows have the k and omega of the top, omega not below that of the viscous
// sublayer; the wall has no k and Menter's omega.
LBM_HD LBM_INLINE void start_site(const View& c, int64_t s) {
    const Top top = top_of(c, s);
    const double nu = viscosity(c.t, top.rho, top.theta);
    for (int a = 0; a < 3; ++a) row(c, s, a, 0) = 0.0;
    // ==================== k-omega SST: begin (turbulence.md 14.5)
    if (c.t.model == SST) {
        row(c, s, 3, 0) = sst::wall_omega(nu, grid(c, Y)[1]);
        for (int k = 1; k < c.t.n_rows; ++k) {
            const double sub = sst::sublayer_omega(nu, grid(c, SQUARE)[k]);
            row(c, s, 0, k) = top.u[0];
            row(c, s, 1, k) = top.u[1];
            row(c, s, 2, k) = top.nt;
            row(c, s, 3, k) = top.nw > sub ? top.nw : sub;
        }
        return;
    }
    // ==================== k-omega SST: end
    const double nt = c.t.stream * nu;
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
    L_NOW,            // nu~, or k, of the iteration
    L_UP, L_PIV,      // the solve
    L_D0, L_D1, L_D2, L_D3, L_D4,
    L_LAY,            // the layer at a row, within 0..2 (own_of(), fed_of())
    L_TU, L_TV, L_TW, // the velocity of the cells at a row, and their weight there
    L_COMMON,         // the lines with nu~
    // with the k-omega SST model (L_T, L_DT, L_GT are those of k)
    L_W = L_COMMON, L_DW, L_GW, // omega of the own rows, its steps, what the exchange changes
    L_NOWW,           // omega of the iteration
    L_UL, L_VL,       // the velocity of the iteration
    L_F1, L_F2, L_CROSS, L_NUT, // the model's functions and the eddy viscosity of the iteration
    L_ALL
};
// The line L_PART, weights of the rows in the momentum of the cells, lies behind the others; and
// the lines of scratch of a column with it.
LBM_HD LBM_INLINE int part_line(const lbm_wall_columns_table& t) {
    return t.model == SST ? (int)L_ALL : (int)L_COMMON;
}
LBM_HD LBM_INLINE int scratch_lines(const lbm_wall_columns_table& t) { return part_line(t) + 1; }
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
    const int lines = state_lines(c.t);
    const bool two = c.t.model == SST;
    const double* b = c.t.frame + FRAME * s + 9;
    const uint32_t s0 = c.t.side_start[s], s1 = c.t.side_start[s + 1];
    const double ul = row(c, s, 0, last), vl = row(c, s, 1, last);
    const double tl = row(c, s, 2, last), rl = air(c, s, 0, last);
    const double wl = two ? row(c, s, 3, last) : 0.0;
    // the top's stream without rotation over the bent wall is (I + y S)^-1 (I + y_h S) u_h
    const double yl = grid(c, Y)[last];
    const double wide0 = ul + yl * (b[0] * ul + b[1] * vl);
    const double wide1 = vl + yl * (b[2] * ul + b[3] * vl);
    const double most = ul * ul + vl * vl;
    double jv = 0.0, before = 0.0;
    double own[4] = {0.0, 0.0, 0.0, 0.0};
    for (int a = 0; a < lines; ++a) own[a] = row(c, s, a, 0);
    for (int k = 0; k < n; ++k) {
        const double u = own[0], v = own[1], t = own[2];
        x.at(L_U, k) = u;
        x.at(L_V, k) = v;
        x.at(L_T, k) = x.at(L_NOW, k) = t;
        if (two) {
            x.at(L_W, k) = x.at(L_NOWW, k) = own[3];
            x.at(L_UL, k) = u;
            x.at(L_VL, k) = v;
        }
        double next[4] = {0.0, 0.0, 0.0, 0.0};
        if (k < last) {
            for (int a = 0; a < lines; ++a) {
                next[a] = row(c, s, a, k + 1);
                x.at(a < 3 ? L_DU + a : (int)L_DW, k) = next[a] - own[a];
            }
        }
        const double rho = air(c, s, 0, k), rise = air(c, s, 1, k);
        const Metric m = metric(b, grid(c, Y)[k]);
        const double light = 1.0 / rho;
        const double per = light * m.one;
        const double fu = rho * u, fv = rho * v;
        double rate = 0.0, gu = 0.0, gv = 0.0, gt = 0.0, gw = 0.0, div = 0.0, pu = 0.0, pv = 0.0;
        for (uint32_t i = s0; i < s1; ++i) {
            const double* e = c.t.side + (int64_t)SIDE * i;
            const uint32_t o = c.t.side_site[i];
            const double w0 = m.c[0] * e[0] + m.c[1] * e[1], w1 = m.c[2] * e[0] + m.c[3] * e[1];
            if (o == NONE) {
                // where the wall ends the stream at the top of the column comes in, without
                // rotation and with the top's density (wall_column.md 3.6)
                const double iu = (m.c[0] * wide0 + m.c[2] * wide1) * m.one;
                const double iv = (m.c[1] * wide0 + m.c[3] * wide1) * m.one;
                const double f = 0.5 * ((fu + rl * iu) * w0 + (fv + rl * iv) * w1) * per;
                const double g = f < 0.0 ? -f : 0.0;
                rate += g;
                gu += g * (iu - u);
                gv += g * (iv - v);
                gt += g * (tl - t);
                if (two) gw += g * (wl - own[3]);
                continue;
            }
            double other[4] = {row(c, o, 0, k), row(c, o, 1, k), row(c, o, 2, k), 0.0};
            if (two) other[3] = row(c, o, 3, k);
            double d[4];
            beside(e + 4, other, own, d, lines);
            const double ro = air(c, o, 0, k);
            const double fa = ro * (u + d[0]), fb = ro * (v + d[1]);
            const double f = 0.5 * ((fu + fa) * w0 + (fv + fb) * w1) * per;
            const double g = f < 0.0 ? -f : 0.0;
            rate += g;
            gu += g * d[0];
            gv += g * d[1];
            gt += g * d[2];
            if (two) gw += g * d[3];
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
        if (two) x.at(L_GW, k) = gw;
        x.at(L_OFF, k) = off;
        x.at(L_REST, k) = rate - keep;
        x.at(L_NU, k) = viscosity(c.t, rho, top.theta + c.t.half * (most - u * u - v * v));
        x.at(L_HM, k) = 0.5 * grid(c, MIDDLE)[k] * light;
        // the drive is heavier in light fluid, and along the bent wall's own lines
        const double l = rl * light * m.one;
        x.at(L_R0, k) = l * m.c[0];
        x.at(L_R1, k) = l * 0.5 * (m.c[1] + m.c[2]);
        x.at(L_R2, k) = l * m.c[3];
        for (int a = 0; a < lines; ++a) own[a] = next[a];
    }
}

// Viscosity times density with that of the turbulence.
LBM_HD LBM_INLINE double friction(double rho, double nu, double t) {
    const double chi = t / nu;
    const double q = chi * chi * chi;
    return rho * (nu + t * (q / (q + C3)));
}

// The cells under column s at its rows, sums over the cells that hold a row, into lines of x:
// their velocity along the wall in the frame of the site (lu, lv), their pressure times three
// (lp), their density (lr), and the weights (lw). Only for the rows over the height of one cell:
// what lies under it always is of the layer (layer_rows()), and most rows lie there.
LBM_HD LBM_INLINE void cells_rows(const View& c, int64_t s, const Scratch& x, int lu, int lv,
                                  int lp, int lr, int lw) {
    const int n = c.t.n_rows;
    const double* f = c.t.frame + FRAME * s;
    const double* y = grid(c, Y);
    int k1 = 0;
    while (k1 < n && y[k1] <= 1.0) ++k1;
    for (int k = 0; k < n; ++k) {
        x.at(lu, k) = 0.0;
        x.at(lv, k) = 0.0;
        x.at(lp, k) = 0.0;
        x.at(lr, k) = 0.0;
        x.at(lw, k) = 0.0;
    }
    for (uint32_t i = c.t.share_start[s]; i < c.t.share_start[s + 1]; ++i) {
        const uint32_t cell = c.t.share_cell[i];
        const uint32_t w0 = c.t.weight_start[cell], nw = c.t.weight_start[cell + 1] - w0;
        const int k0 = (int)c.t.first_row[cell];
        const uint32_t j0 = k1 > k0 ? (uint32_t)(k1 - k0) : 0u;
        if (j0 >= nw) continue;
        const double* v = c.values + (int64_t)VALUES * cell;
        double z[3];
        const double all =
            c.t.share[SHARE * (int64_t)i] * along(c.t.under + 4 * (int64_t)cell, v, z);
        const double zu = dot(z, f + 3), zv = dot(z, f + 6);
        const double rho = 1.0 + v[0], p = rho * v[4];
        for (uint32_t j = j0; j < nw; ++j) {
            const int k = k0 + (int)j;
            const double o = all * c.t.weights[w0 + j];
            x.at(lu, k) += o * zu;
            x.at(lv, k) += o * zv;
            x.at(lp, k) += o * p;
            x.at(lr, k) += o * rho;
            x.at(lw, k) += o;
        }
    }
}

// The layer at each row of column s, into line l of x, from the lines of cells_rows(); the
// lines lu and lv become the velocity of the cells at the rows. The layer is
// where the cells do not have the speed of the stream of the top: from the wall up to the first
// row where they have it. The stream has the total pressure of the top, so at the pressure p of
// the cells of a row its speed is u^2 = u_h^2 - 2 (p - p_h) / rho, with the mean of the two
// densities. The line gets h within 0..2: 0 where the cells have 98 % of u^2, 1 where they have
// 97 % (the row keeps its own equation from there on), 2 where they have 96 % or less (the cells
// get all of the row back). A row without cells is of the layer (2): what lies under the height
// of one cell (the cells do not hold it, and cells_rows() leaves it out), and a row that no cell
// holds (docs/spec/wall_column.md 4.2).
LBM_HD LBM_INLINE void layer_rows(const View& c, int64_t s, const Scratch& x, int lu, int lv,
                                  int lp, int lr, int lw, int l) {
    const int n = c.t.n_rows;
    const Top top = top_of(c, s);
    const double all = top.u[0] * top.u[0] + top.u[1] * top.u[1];
    const double ph = top.rho * top.theta;
    double least = 1.0;
    bool first = true;
    for (int k = 0; k < n; ++k) {
        const double m = x.at(lw, k);
        if (m <= 0.0) {
            x.at(l, k) = 2.0;
            continue;
        }
        const double one = 1.0 / m;
        const double u = x.at(lu, k) * one, v = x.at(lv, k) * one;
        const double p = x.at(lp, k) * one, rho = x.at(lr, k) * one;
        x.at(lu, k) = u;
        x.at(lv, k) = v;
        // (the pressure is a third of density times temperature)
        const double stream = all - (4.0 / 3.0) * (p - ph) / (rho + top.rho);
        const double lack = stream > 0.0 ? 1.0 - (u * u + v * v) / stream : 1.0;
        least = first || lack < least ? lack : least;
        first = false;
        const double h = least * LAYER_STEEP - 2.0;
        x.at(l, k) = h < 0.0 ? 0.0 : (h > 2.0 ? 2.0 : h);
    }
}

// Weights L_PART of the rows in the momentum of the cells under the column, and behind them how
// much more of it the cells have than the rows, both over the velocity of the old top. A cell
// counts by how much of it is of the layer, as in what the cells get back (give_cells()): the
// rows hold the momentum of the cells of the layer, not that of the stream over it
// (docs/spec/wall_column.md 3.4). The lines L_TU and L_TV get the velocity of the cells at the
// rows and L_LAY the layer at the rows; L_D0 and L_D1 hold the cells' pressure and density
// meanwhile.
LBM_HD LBM_INLINE void momentum(const View& c, int64_t s, const Scratch& x) {
    const int n = c.t.n_rows;
    double* want = x.part + n;
    const double* f = c.t.frame + FRAME * s;
    const double ul = x.at(L_U, n - 1), vl = x.at(L_V, n - 1);
    double top3[3], have[3] = {0.0, 0.0, 0.0};
    for (int a = 0; a < 3; ++a) top3[a] = ul * f[3 + a] + vl * f[6 + a];
    for (int k = 0; k < n; ++k) x.part[k] = 0.0;
    cells_rows(c, s, x, L_TU, L_TV, L_D0, L_D1, L_TW);
    layer_rows(c, s, x, L_TU, L_TV, L_D0, L_D1, L_TW, L_LAY);
    for (uint32_t i = c.t.share_start[s]; i < c.t.share_start[s + 1]; ++i) {
        const uint32_t cell = c.t.share_cell[i];
        const uint32_t w0 = c.t.weight_start[cell], nw = c.t.weight_start[cell + 1] - w0;
        const int k0 = (int)c.t.first_row[cell];
        double keep = 0.0;
        for (uint32_t j = 0; j < nw; ++j) {
            keep += c.t.weights[w0 + j] * fed_of(x.at(L_LAY, k0 + (int)j));
        }
        double z[3];
        const double all =
            c.t.share[SHARE * (int64_t)i] *
            along(c.t.under + 4 * (int64_t)cell, c.values + (int64_t)VALUES * cell, z);
        const double w = all * keep;
        for (int a = 0; a < 3; ++a) have[a] += w * (z[a] - top3[a]);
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

// Of row k in the iteration: with nu~, or with the eddy viscosity of the k-omega SST model that
// blend_rows() left in L_NUT.
LBM_HD LBM_INLINE double friction_row(const View& c, int64_t s, const Scratch& x, int k) {
    if (c.t.model == SST) return air(c, s, 0, k) * (x.at(L_NU, k) + x.at(L_NUT, k));
    return friction(air(c, s, 0, k), x.at(L_NU, k), x.at(L_NOW, k));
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
    double m0 = friction_row(c, s, x, 0);
    double m1 = friction_row(c, s, x, 1);
    LBM_ROWS
    for (int k = 1; k < n; ++k) {
        double a = 0.0, di = 1.0, cc = 0.0, d[R] = {0.0, 0.0, 0.0, 0.0, 0.0};
        if (k < last) {
            const double m2 = friction_row(c, s, x, k + 1);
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
            // a row over the layer holds the velocity of the cells at its height: of its own
            // equation stays what the row is of the layer (docs/spec/wall_column.md 3.9)
            const double in = own_of(x.at(L_LAY, k)), over = 1.0 - in;
            a *= in;
            cc *= in;
            di = in * di + over;
            d[0] = in * d[0] + over * (x.at(L_TU, k) - x.at(L_U, k));
            d[1] = in * d[1] + over * (x.at(L_TV, k) - x.at(L_V, k));
            d[2] *= in;
            d[3] *= in;
            d[4] *= in;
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

// ==================== k-omega SST: begin (turbulence.md 14.5)
// The functions of the model at the rows: F1, F2, the cross diffusion that the equation of omega
// gets, and the eddy viscosity, from the velocity, k and omega of the iteration. The slopes are
// those across the rows; the wall has no turbulence and the top row the functions and the strain
// of the row below it.
LBM_HD LBM_INLINE void blend_rows(const View& c, const Scratch& x) {
    const int n = c.t.n_rows, last = n - 1;
    x.at(L_F1, 0) = 1.0;
    x.at(L_F2, 0) = 1.0;
    x.at(L_CROSS, 0) = 0.0;
    x.at(L_NUT, 0) = 0.0;
    double strain = 0.0, f1 = 1.0, f2 = 1.0;
    LBM_ROWS
    for (int j = 1; j < last; ++j) {
        const double h = 0.5 * grid(c, MIDDLE)[j];
        const double g0 = (x.at(L_UL, j + 1) - x.at(L_UL, j - 1)) * h;
        const double g1 = (x.at(L_VL, j + 1) - x.at(L_VL, j - 1)) * h;
        strain = sqrt(g0 * g0 + g1 * g1);
        const double k = x.at(L_NOW, j), w = x.at(L_NOWW, j);
        const double gkgw = ((x.at(L_NOW, j + 1) - x.at(L_NOW, j - 1)) * h) *
                            ((x.at(L_NOWW, j + 1) - x.at(L_NOWW, j - 1)) * h);
        const sst::Blend b = sst::blend(x.at(L_NU, j), k, w, grid(c, Y)[j], gkgw, c.t.cd_min);
        f1 = b.f1;
        f2 = b.f2;
        x.at(L_F1, j) = f1;
        x.at(L_F2, j) = f2;
        x.at(L_CROSS, j) = (1.0 - b.f1) * b.cross;
        x.at(L_NUT, j) = sst::eddy_viscosity(k, w, strain * b.f2);
    }
    x.at(L_F1, last) = f1;
    x.at(L_F2, last) = f2;
    x.at(L_CROSS, last) = 0.0;
    x.at(L_NUT, last) = sst::eddy_viscosity(x.at(L_NOW, last), x.at(L_NOWW, last), strain * f2);
}

// The change of the velocity with the acceleration into `change`, and the velocity of the
// iteration.
LBM_HD LBM_INLINE void velocity_rows(const View& c, int64_t s, const Scratch& x,
                                     const double* acc) {
    LBM_ROWS
    for (int k = 0; k < c.t.n_rows; ++k) {
        const double d2 = x.at(L_D2, k), d3 = x.at(L_D3, k), d4 = x.at(L_D4, k);
        const double du = x.at(L_D0, k) + acc[0] * d2 + acc[1] * d3;
        const double dv = x.at(L_D1, k) + acc[0] * d3 + acc[1] * d4;
        change(c, s, 0, k) = du;
        change(c, s, 1, k) = dv;
        x.at(L_UL, k) = x.at(L_U, k) + du;
        x.at(L_VL, k) = x.at(L_V, k) + dv;
    }
}

// What row j gives the diffusion of k or omega: the molecular viscosity and sigma times the eddy
// viscosity, sigma between its inner value s1 and its outer value s2.
LBM_HD LBM_INLINE double spread_of(const Scratch& x, int j, double s1, double s2) {
    return x.at(L_NU, j) + (s2 + x.at(L_F1, j) * (s1 - s2)) * x.at(L_NUT, j);
}

// The lines of the equations of k and omega in the inner row j: diffusion and the transport off
// the wall.
LBM_HD LBM_INLINE void spread_row(const View& c, const Scratch& x, int j, double s1, double s2,
                                  double* a, double* cc) {
    const double o = x.at(L_OFF, j);
    const double below = grid(c, BELOW)[j], above = grid(c, ABOVE)[j];
    const double middle = grid(c, MIDDLE)[j];
    const double oa = o > 0.0 ? o : 0.0;
    const double oc = oa - o;
    const double far = spread_of(x, j, s1, s2);
    *a = -(far + spread_of(x, j - 1, s1, s2)) * (0.5 * below * middle) - oa * below;
    *cc = -(far + spread_of(x, j + 1, s1, s2)) * (0.5 * above * middle) - oc * above;
}

// Square of the strain rate of the inner row j at the velocity of the iteration.
LBM_HD LBM_INLINE double strain2_row(const View& c, const Scratch& x, int j) {
    const double h = 0.5 * grid(c, MIDDLE)[j];
    const double q0 = (x.at(L_UL, j + 1) - x.at(L_UL, j - 1)) * h;
    const double q1 = (x.at(L_VL, j + 1) - x.at(L_VL, j - 1)) * h;
    return q0 * q0 + q1 * q1;
}

// The change of k at the velocity of the iteration into `change`: the production per k, limited,
// at the left; the destruction in the row's own line. L_NOW takes the new k. `end`: the change at
// the top.
LBM_HD LBM_INLINE void solve_k(const View& c, int64_t s, const Scratch& x, double end) {
    const int n = c.t.n_rows, last = n - 1;
    const double sustain = sst::BETA_STAR * c.t.amb_omega * c.t.amb_k;
    double piv = 1.0 / 1.0, up = 0.0, q = 0.0;
    x.at(L_PIV, 0) = piv;
    x.at(L_UP, 0) = up;
    change(c, s, 2, 0) = q;
    LBM_ROWS
    for (int j = 1; j < n; ++j) {
        double a = 0.0, di = 1.0, cc = 0.0, e = end;
        if (j < last) {
            const double s2 = strain2_row(c, x, j);
            const double wl = x.at(L_NOWW, j);
            const double r = sst::rate(wl, sqrt(s2) * x.at(L_F2, j));
            const double limit = (sst::P_LIMIT * sst::BETA_STAR) * wl;
            const double q0 = s2 / r;
            const double qk = q0 < limit ? q0 : limit;
            spread_row(c, x, j, sst::SIGMA_K1, sst::SIGMA_K2, &a, &cc);
            const double out = sst::BETA_STAR * wl;
            di = 1.0 - a - cc + x.at(L_REST, j) + out;
            e = x.at(L_GT, j) + ((x.at(L_NOW, j) * qk + sustain) - out * x.at(L_T, j)) +
                a * x.at(L_DT, j - 1) - cc * x.at(L_DT, j);
        }
        const double w = a * piv;
        piv = 1.0 / (di - w * up);
        up = cc;
        q = e - w * q;
        change(c, s, 2, j) = q;
        x.at(L_PIV, j) = piv;
        x.at(L_UP, j) = up;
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

// The change of omega from the same values into `change`: the destruction as a Newton step around
// the value of the iteration, the cross diffusion where it takes in proportion to omega. The rows
// in the viscous sublayer hold its omega: those below y+ = 2.5 with the friction velocity of the
// rows before the step, where that omega is above the top's, `top` (a wall without friction has
// y+ < 2.5 on every row, and the sublayer's omega falls below the stream's with 1 / y^2: at rest,
// at a separation or stagnation point; turbulence.md 14.5). L_NOWW takes the new omega. `end`:
// the change at the top.
LBM_HD LBM_INLINE void solve_omega(const View& c, int64_t s, const Scratch& x, double end,
                                   double top) {
    const int n = c.t.n_rows, last = n - 1;
    const double nu0 = x.at(L_NU, 0);
    const double u1 = x.at(L_U, 1), v1 = x.at(L_V, 1);
    const double ut2 = nu0 * (sqrt(u1 * u1 + v1 * v1) * grid(c, BELOW)[1]);
    const double edge = sst::SUBLAYER_2 * (nu0 * nu0);
    const double amb2 = c.t.amb_omega * c.t.amb_omega;
    double piv = 1.0 / 1.0, up = 0.0;
    double q = sst::wall_omega(nu0, grid(c, Y)[1]) - x.at(L_W, 0);
    x.at(L_PIV, 0) = piv;
    x.at(L_UP, 0) = up;
    change(c, s, 3, 0) = q;
    LBM_ROWS
    for (int j = 1; j < n; ++j) {
        double a = 0.0, di = 1.0, cc = 0.0, e = end;
        if (j < last) {
            const double iy2 = grid(c, SQUARE)[j];
            const double sub = sst::sublayer_omega(x.at(L_NU, j), iy2);
            if (ut2 < edge * iy2 && sub > top) {
                e = sub - x.at(L_W, j);
            } else {
                const double s2 = strain2_row(c, x, j);
                const double wl = x.at(L_NOWW, j), f1 = x.at(L_F1, j);
                const double r = sst::rate(wl, sqrt(s2) * x.at(L_F2, j));
                const double limit = (sst::P_LIMIT * sst::BETA_STAR) * wl * r;
                const double beta = sst::BETA_2 + f1 * (sst::BETA_1 - sst::BETA_2);
                const double gamma = sst::GAMMA_2 + f1 * (sst::GAMMA_1 - sst::GAMMA_2);
                const double pw = gamma * (s2 < limit ? s2 : limit);
                spread_row(c, x, j, sst::SIGMA_W1, sst::SIGMA_W2, &a, &cc);
                const double bw = beta * wl;
                const double cr = x.at(L_CROSS, j);
                const double give = cr > 0.0 ? cr : 0.0;
                const double take = cr > 0.0 ? 0.0 : cr / wl;
                const double w0 = x.at(L_W, j);
                di = 1.0 - a - cc + x.at(L_REST, j) + 2.0 * bw - take;
                const double src = (pw + beta * amb2 + give) + take * w0 + bw * (wl - 2.0 * w0);
                e = x.at(L_GW, j) + src + a * x.at(L_DW, j - 1) - cc * x.at(L_DW, j);
            }
        }
        const double w = a * piv;
        piv = 1.0 / (di - w * up);
        up = cc;
        q = e - w * q;
        change(c, s, 3, j) = q;
        x.at(L_PIV, j) = piv;
        x.at(L_UP, j) = up;
    }
    q *= piv;
    LBM_ROWS
    for (int k = last; k >= 0; --k) {
        if (k < last) q = (change(c, s, 3, k) - x.at(L_UP, k) * q) * x.at(L_PIV, k);
        change(c, s, 3, k) = q;
        const double w0 = x.at(L_W, k);
        const double t = w0 + q;
        x.at(L_NOWW, k) = t > 0.0 ? t : w0;
    }
}
// ==================== k-omega SST: end

// The step is solved twice, the second time with the nu~ (or the velocity, k and omega) the first
// one found.
constexpr int ITERATIONS = 2;

// The velocity of the step up to the acceleration, and the acceleration that gives the cells'
// momentum.
LBM_HD LBM_INLINE void velocity_site(const View& c, int64_t s, const Scratch& x) {
    const int n = c.t.n_rows, last = n - 1;
    const Top top = top_of(c, s);
    if (c.t.model == SST) blend_rows(c, x);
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
    const Top top = top_of(c, s);
    const double end = top.nt - row(c, s, 2, n - 1);
    if (c.t.model == SST) {
        velocity_rows(c, s, x, acc);
        solve_k(c, s, x, end);
        solve_omega(c, s, x, top.nw - row(c, s, 3, n - 1), top.nw);
        return;
    }
    solve_turbulence(c, s, x, acc, end);
}

// The viscosity at the wall, where the temperature has the total enthalpy of the top.
LBM_HD LBM_INLINE void wall_viscosity(const View& c, int64_t s) {
    const Top top = top_of(c, s);
    const double h = top.theta + c.t.half * (top.u[0] * top.u[0] + top.u[1] * top.u[1]);
    const double r = top.rho * top.theta / h;
    c.mu_w[s] = r * viscosity(c.t, r, h);
}

// The rows after the step: nu~, or k, not below zero; omega stays above it.
LBM_HD LBM_INLINE void rows_site(const View& c, int64_t s) {
    const bool two = c.t.model == SST;
    for (int k = 0; k < c.t.n_rows; ++k) {
        row(c, s, 0, k) += change(c, s, 0, k);
        row(c, s, 1, k) += change(c, s, 1, k);
        const double t = row(c, s, 2, k) + change(c, s, 2, k);
        row(c, s, 2, k) = t > 0.0 ? t : 0.0;
        if (two) {
            const double w = row(c, s, 3, k) + change(c, s, 3, k);
            if (w > 0.0) row(c, s, 3, k) = w;
        }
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
// gradients along the wall. With the k-omega SST model k and the inverse of omega: the mean of
// that inverse over a cell keeps the cell's eddy viscosity. Behind them how much of each row is
// of the layer.
LBM_HD LBM_INLINE int give_lines(const lbm_wall_columns_table& t) { return 3 * state_lines(t) + 1; }

LBM_HD LBM_INLINE void give_rows(const View& c, int64_t s, const Scratch& w) {
    const int n = c.t.n_rows;
    const int nl = state_lines(c.t);
    const bool two = c.t.model == SST;
    const double top[2] = {row(c, s, 0, n - 1), row(c, s, 1, n - 1)};
    const uint32_t s0 = c.t.side_start[s], s1 = c.t.side_start[s + 1];
    // the cells above the layer keep what they have (wall_column.md 4.2); the first lines hold
    // the cells at the rows meanwhile
    cells_rows(c, s, w, 0, 1, 2, 3, 4);
    layer_rows(c, s, w, 0, 1, 2, 3, 4, 3 * nl);
    for (int k = 0; k < n; ++k) {
        const double own[3] = {row(c, s, 0, k), row(c, s, 1, k), row(c, s, 2, k)};
        const double slow = two ? 1.0 / row(c, s, 3, k) : 0.0;
        double g[8] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (uint32_t i = s0; i < s1; ++i) {
            const uint32_t o = c.t.side_site[i];
            if (o == NONE) continue;
            const double* e = c.t.side + (int64_t)SIDE * i;
            const double other[3] = {row(c, o, 0, k), row(c, o, 1, k), row(c, o, 2, k)};
            double d[3];
            beside(e + 4, other, own, d, 3);
            for (int a = 0; a < 3; ++a) {
                g[a] += e[2] * d[a];
                g[4 + a] += e[3] * d[a];
            }
            if (two) {
                const double dd = 1.0 / row(c, o, 3, k) - slow;
                g[3] += e[2] * dd;
                g[7] += e[3] * dd;
            }
        }
        w.at(0, k) = own[0] - top[0];
        w.at(1, k) = own[1] - top[1];
        w.at(2, k) = own[2];
        if (two) w.at(3, k) = slow;
        for (int a = 0; a < nl; ++a) {
            w.at(nl + a, k) = g[a];
            w.at(2 * nl + a, k) = g[4 + a];
        }
    }
}

// What column s gives the cells of its shares `first`, `first + every`, ..., before the weight of
// the share: the velocity (turned to the wall of the cell) over the cell's, and nu~ (or k and
// the inverse of omega), both for the part of the cell that is of the layer; and that part.
LBM_HD LBM_INLINE void give_cells(const View& c, int64_t s, const Scratch& w, uint32_t first,
                                  uint32_t every) {
    const int n = c.t.n_rows;
    const int nl = state_lines(c.t);
    const double top[2] = {row(c, s, 0, n - 1), row(c, s, 1, n - 1)};
    const double* f = c.t.frame + FRAME * s;
    for (uint32_t i = c.t.share_start[s] + first; i < c.t.share_start[s + 1]; i += every) {
        const uint32_t cell = c.t.share_cell[i];
        const double* q = c.t.share + SHARE * (int64_t)i;
        // half of the gradient: the weights are exact for linear functions and this takes their
        // second-order error away. A cell whose weights are not has no offset in the table
        const double e0 = 0.5 * q[1], e1 = 0.5 * q[2];
        const uint32_t w0 = c.t.weight_start[cell], nw = c.t.weight_start[cell + 1] - w0;
        const int k0 = (int)c.t.first_row[cell];
        double o[4] = {0.0, 0.0, 0.0, 0.0};
        double keep = 0.0;
        for (uint32_t j = 0; j < nw; ++j) {
            const double m = c.t.weights[w0 + j];
            const int k = k0 + (int)j;
            for (int a = 0; a < nl; ++a) {
                o[a] += m * (w.at(a, k) + (w.at(nl + a, k) * e0 + w.at(2 * nl + a, k) * e1));
            }
            keep += m * fed_of(w.at(3 * nl, k));
        }
        const double u = o[0] + top[0], v = o[1] + top[1];
        double x[3], y[3], z[3];
        for (int a = 0; a < 3; ++a) x[a] = u * f[3 + a] + v * f[6 + a];
        const double* under = c.t.under + 4 * (int64_t)cell;
        turn(x, f, under, y);
        const double* own = c.values + (int64_t)VALUES * cell;
        along(under, own, z);
        double* got = c.got + GOT * (int64_t)(i - c.got_first);
        for (int a = 0; a < 3; ++a) got[a] = keep * (y[a] - z[a]);
        got[3] = own[5] + keep * (o[2] - own[5]);
        if (nl > 3) {
            const double slow = 1.0 / own[6];
            got[4] = slow + keep * (o[3] - slow);
        } else {
            got[4] = o[3];
        }
        got[5] = keep;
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
        const double* g = c.got + GOT * (int64_t)(k - c.got_first);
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
        sum += w * c.back[BACK * cell + 5];
    }
    for (int a = 0; a < 3; ++a) c.left[3 * s + a] = sum > 0.0 ? p[a] / sum : 0.0;
}

// It goes back evenly over the cells of each column, as far as they are of the layer.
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
    const double keep = back[5];
    for (int a = 0; a < 3; ++a) back[a] -= keep * (v[a] - f * n[a]);
    back[3] = back[3] > 0.0 ? back[3] : 0.0;
    if (c.t.model == SST) {
        // omega from the mean of its inverse, not above that of the wall with the viscosity of
        // the stream
        const double most = 1.0 / sst::wall_omega(c.t.nu, grid(c, Y)[1]);
        back[4] = 1.0 / (back[4] > most ? back[4] : most);
    }
}

} // namespace columns
} // namespace lbm
