/* Lock-free allocation-free ISO C99 real-time inner kernel for the W7-X digital twin:
 *   1) w7x_pde_step_batch_c : batched implicit backward-Euler 1D cylindrical/flux-surface
 *      transport-PDE step (Thomas O(N) tridiagonal elimination + NRL Spitzer equipartition
 *      + neoclassical L/R bootstrap current evolution) across M = 38 tangent-linear states.
 *   2) w7x_fista_box_slew_qp_c : accelerated Nesterov FISTA receding-horizon quadratic
 *      program solver with sequential superconducting slew-rate and box projection.
 */

#include <math.h>
#include <stddef.h>

static double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static double max_d(double a, double b) {
    return a > b ? a : b;
}

static double min_d(double a, double b) {
    return a < b ? a : b;
}

static void solve_tridiag_1(
    int n,
    const double *low,
    const double *dia,
    const double *upp,
    const double *rhs,
    double *sol,
    double *c_star,
    double *d_star
) {
    double inv0 = 1.0 / max_d(dia[0], 1.0e-15);
    c_star[0] = upp[0] * inv0;
    d_star[0] = rhs[0] * inv0;
    for (int k = 1; k < n; ++k) {
        double denom = max_d(dia[k] - low[k] * c_star[k - 1], 1.0e-15);
        double inv_d = 1.0 / denom;
        c_star[k] = (k < n - 1) ? (upp[k] * inv_d) : 0.0;
        d_star[k] = (rhs[k] - low[k] * d_star[k - 1]) * inv_d;
    }
    sol[n - 1] = d_star[n - 1];
    for (int k = n - 2; k >= 0; --k) {
        sol[k] = d_star[k] - c_star[k] * sol[k + 1];
    }
}

/* params_vec[17]:
 *  0: minor_radius_m, 1: major_radius_m, 2: eps_eff_core, 3: eps_eff_edge,
 *  4: itg_crit, 5: tem_crit, 6: itg_stiff, 7: tem_stiff,
 *  8: d_part_base, 9: v_pinch_edge, 10: carbon_frac, 11: bootstrap_coeff_ka,
 *  12: lr_time_2kev, 13: edge_te_kev, 14: edge_ti_kev, 15: edge_ne_19, 16: dr_m
 */
int w7x_pde_step_batch_c(
    int m_batch,
    int n,
    const double *states_in,
    const double *p,
    const double *rho,
    const double *shell_vol,
    const double *w_ecrh,
    const double *w_nbi,
    const double *shape_gas,
    const double *shape_pel,
    const double *metric_g_rr,
    const double *actuators,
    double dt_s,
    double *states_out
) {
    if (n < 4 || n > 64 || m_batch < 1) {
        return -1;
    }
    const int nx = 3 * n + 1;
    const double a_min = p[0], r_maj = p[1], eps_c = p[2], eps_e = p[3];
    const double itg_c = p[4], tem_c = p[5], itg_s = p[6], tem_s = p[7];
    const double d_base = p[8], v_edge = p[9], f_carb = p[10], c_bs = p[11];
    const double tau_lr0 = p[12], te_edge = p[13], ti_edge = p[14], ne_edge = p[15], dr = p[16];
    const double dr2 = dr * dr;
    const double elem_charge = 1.602176634e-19;
    const double mw_to_kev19 = 1.0e6 / (elem_charge * 1.0e22);

    const double p_ecrh = max_d(actuators[0], 0.0);
    const double p_nbi = max_d(actuators[1], 0.0);
    const double s_gas = max_d(actuators[2], 0.0);
    const double s_pel = max_d(actuators[3], 0.0);
    const double i_eccd = actuators[4];

    double te[64], ti[64], ne[64], chi_e[64], chi_i[64], d_n[64], v_n[64];
    double low[64], dia[64], upp[64], rhs[64], c_star[64], d_star[64];
    double ne_new[64], te_star[64], ti_star[64], te_new[64], ti_new[64], p_tot[64];

    for (int b = 0; b < m_batch; ++b) {
        const double *xin = states_in + (size_t)b * (size_t)nx;
        double *xout = states_out + (size_t)b * (size_t)nx;
        for (int j = 0; j < n; ++j) {
            te[j] = max_d(xin[j], 0.03);
            ti[j] = max_d(xin[n + j], 0.03);
            ne[j] = max_d(xin[2 * n + j], 0.25);
        }
        double itor = xin[3 * n];

        for (int j = 0; j < n; ++j) {
            double dte, dti, dne;
            if (j == 0) {
                dte = (te[1] - te[0]) / dr;
                dti = (ti[1] - ti[0]) / dr;
                dne = (ne[1] - ne[0]) / dr;
            } else if (j == n - 1) {
                dte = (te[n - 1] - te[n - 2]) / dr;
                dti = (ti[n - 1] - ti[n - 2]) / dr;
                dne = (ne[n - 1] - ne[n - 2]) / dr;
            } else {
                dte = (te[j + 1] - te[j - 1]) / (2.0 * dr);
                dti = (ti[j + 1] - ti[j - 1]) / (2.0 * dr);
                dne = (ne[j + 1] - ne[j - 1]) / (2.0 * dr);
            }
            double a_lte = clamp_d(-a_min * dte / max_d(te[j], 0.04), 0.0, 14.0);
            double a_lti = clamp_d(-a_min * dti / max_d(ti[j], 0.04), 0.0, 14.0);
            double a_ln = clamp_d(-a_min * dne / max_d(ne[j], 0.30), -2.0, 12.0);

            double sj = rho[j] * rho[j];
            double eps_eff = eps_c + (eps_e - eps_c) * sj;
            double eps_fac = pow(eps_eff / 0.01, 1.5);
            double aln_pos = max_d(a_ln, 0.0);
            double er_supp = 1.0 / (1.0 + 0.75 * aln_pos + 0.30 * a_lti);
            double ne_den = max_d(ne[j] / 5.0, 0.25);

            double c_neo_e = 0.022 * eps_fac * pow(max_d(te[j], 0.05), 1.5) / ne_den;
            double c_neo_i = 0.068 * eps_fac * pow(max_d(ti[j], 0.05), 1.5) * er_supp / ne_den;

            double itg_ceff = itg_c + 0.85 * aln_pos;
            double aln_sh = max_d(a_ln - 0.45, 0.0);
            double itg_supp = 1.0 / (1.0 + 1.40 * aln_sh * aln_sh);
            double gb_i = pow(max_d(ti[j], 0.05) / 1.5, 1.5);
            double gb_e = pow(max_d(te[j], 0.05) / 2.0, 1.5);

            double c_tb_i = itg_s * gb_i * max_d(a_lti - itg_ceff, 0.0) * itg_supp;
            double c_tb_e = tem_s * gb_e * (max_d(a_lte - tem_c, 0.0) + 0.12 * max_d(a_ln - 1.6, 0.0));

            double grr = metric_g_rr[j];
            chi_e[j] = clamp_d((c_neo_e + c_tb_e) * grr, 0.018, 10.0);
            chi_i[j] = clamp_d((c_neo_i + c_tb_i) * grr, 0.018, 10.0);
            d_n[j] = d_base * (0.45 + 0.55 * sj) * grr;
            v_n[j] = v_edge * rho[j] * (1.0 + 0.25 * max_d(a_lte - 1.0, 0.0));
        }

        /* 1) Implicit particle PDE */
        for (int j = 0; j < n; ++j) {
            low[j] = 0.0;
            upp[j] = 0.0;
            dia[j] = 1.0;
            rhs[j] = ne[j] + dt_s * (s_gas * shape_gas[j] + s_pel * shape_pel[j]);
        }
        for (int j = 0; j < n - 1; ++j) {
            double r_j = a_min * rho[j];
            double r_jp1 = a_min * rho[j + 1];
            double r_ph = 0.5 * (r_j + r_jp1);
            double d_ph = 0.5 * (d_n[j] + d_n[j + 1]);
            double v_ph = 0.5 * (v_n[j] + v_n[j + 1]);
            double c_dp = dt_s * (r_ph / r_j) * (d_ph / dr2);
            double c_dm = dt_s * (r_ph / r_jp1) * (d_ph / dr2);
            double c_ap = dt_s * (r_ph / r_j) * (0.5 * v_ph / dr);
            double c_am = dt_s * (r_ph / r_jp1) * (0.5 * v_ph / dr);
            upp[j] -= (c_dp - c_ap);
            dia[j] += (c_dp + c_ap);
            low[j + 1] -= (c_dm + c_am);
            dia[j + 1] += (c_dm - c_am);
        }
        double r_last = a_min * rho[n - 1];
        double c_en = dt_s * (a_min / r_last) * (d_n[n - 1] / (0.5 * dr2));
        dia[n - 1] += c_en;
        rhs[n - 1] += c_en * ne_edge;
        solve_tridiag_1(n, low, dia, upp, rhs, ne_new, c_star, d_star);
        for (int j = 0; j < n; ++j) {
            ne_new[j] = clamp_d(ne_new[j], 0.25, 35.0);
        }

        /* 2) Implicit electron & ion thermal diffusion + Spitzer equipartition */
        for (int sp = 0; sp < 2; ++sp) {
            const double *t_old = (sp == 0) ? te : ti;
            const double *chi = (sp == 0) ? chi_e : chi_i;
            const double t_ed = (sp == 0) ? te_edge : ti_edge;
            double *t_st = (sp == 0) ? te_star : ti_star;

            for (int j = 0; j < n; ++j) {
                double q_ec = p_ecrh * w_ecrh[j] * mw_to_kev19;
                double q_nb = (0.58 * p_nbi) * w_nbi[j] * mw_to_kev19;
                double q_src;
                if (sp == 0) {
                    double lgt = log(max_d(te[j], 0.02) / 0.07);
                    double rad = 0.00045 * (f_carb / 0.018) * ne_new[j] * ne_new[j]
                                 * (0.20 * sqrt(te[j]) + 6.0 * exp(-(lgt * lgt) / 1.1));
                    rad = min_d(rad, 0.78 * max_d(q_ec + 0.25 * q_nb, 0.05));
                    q_src = q_ec + 0.25 * q_nb - rad;
                } else {
                    q_src = 0.75 * q_nb;
                }
                low[j] = 0.0;
                upp[j] = 0.0;
                dia[j] = 1.5 * ne_new[j];
                rhs[j] = dia[j] * t_old[j] + dt_s * q_src;
            }
            for (int j = 0; j < n - 1; ++j) {
                double r_j = a_min * rho[j];
                double r_jp1 = a_min * rho[j + 1];
                double r_ph = 0.5 * (r_j + r_jp1);
                double k_ph = 0.5 * (ne_new[j] * chi[j] + ne_new[j + 1] * chi[j + 1]);
                double gp = dt_s * (r_ph / r_j) * (k_ph / dr2);
                double gm = dt_s * (r_ph / r_jp1) * (k_ph / dr2);
                upp[j] -= gp;
                dia[j] += gp;
                low[j + 1] -= gm;
                dia[j + 1] += gm;
            }
            double ge = dt_s * (a_min / r_last) * ((ne_new[n - 1] * chi[n - 1]) / (0.5 * dr2));
            dia[n - 1] += ge;
            rhs[n - 1] += ge * t_ed;
            solve_tridiag_1(n, low, dia, upp, rhs, t_st, c_star, d_star);
            for (int j = 0; j < n; ++j) {
                t_st[j] = clamp_d(t_st[j], 0.03, 18.0);
            }
        }

        double w_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            double nu_eq = 15.7 * ne_new[j] / pow(max_d(te[j], 0.08), 1.5);
            double dec = exp(-2.0 * nu_eq * dt_s);
            double tm = 0.5 * (te_star[j] + ti_star[j]);
            double td = 0.5 * (te_star[j] - ti_star[j]) * dec;
            te_new[j] = clamp_d(tm + td, 0.03, 18.0);
            ti_new[j] = clamp_d(tm - td, 0.03, 18.0);
            p_tot[j] = ne_new[j] * (te_new[j] + 0.92 * ti_new[j]);
            w_sum += p_tot[j] * shell_vol[j];
            xout[j] = te_new[j];
            xout[n + j] = ti_new[j];
            xout[2 * n + j] = ne_new[j];
        }

        double j_drv_sum = 0.0;
        for (int j = 0; j < n; ++j) {
            double dp_dr;
            if (j == 0) dp_dr = (p_tot[1] - p_tot[0]) / dr;
            else if (j == n - 1) dp_dr = (p_tot[n - 1] - p_tot[n - 2]) / dr;
            else dp_dr = (p_tot[j + 1] - p_tot[j - 1]) / (2.0 * dr);
            double te_s = max_d(te_new[j], 0.08);
            double nu_se = 0.012 * ne_new[j] * r_maj / (te_s * te_s);
            double f_coll = 1.0 / (1.0 + sqrt(max_d(nu_se, 1.0e-4)));
            j_drv_sum += (-dp_dr) * f_coll * sqrt(rho[j]);
        }
        double w_mj = 1.5 * w_sum * (elem_charge * 1.0e22) * 1.0e-6;
        double shape_fac = clamp_d((j_drv_sum / (double)n) / 18.0, 0.35, 2.20);
        double i_bs = -c_bs * w_mj * shape_fac;
        double te_core = 0.0;
        int n_c = n < 6 ? n : 6;
        for (int j = 0; j < n_c; ++j) te_core += te_new[j];
        te_core /= (double)n_c;
        double tau_lr = max_d(tau_lr0 * pow(te_core / 1.8, 1.5), 0.35);
        double a_lr = exp(-dt_s / tau_lr);
        xout[3 * n] = itor * a_lr + (i_bs + i_eccd) * (1.0 - a_lr);
    }
    return 0;
}

static void project_mpc_c(
    int n_p,
    double *v,
    double prev_pl,
    double pl_cap,
    double max_step,
    double ec_cap
) {
    double prev = prev_pl;
    for (int k = 0; k < n_p; ++k) {
        double lo = max_d(-pl_cap, prev - max_step);
        double hi = min_d(pl_cap, prev + max_step);
        v[k] = clamp_d(v[k], lo, hi);
        prev = v[k];
    }
    for (int k = n_p; k < 2 * n_p; ++k) {
        v[k] = clamp_d(v[k], -ec_cap, ec_cap);
    }
}

int w7x_fista_box_slew_qp_c(
    int n_p,
    const double *H_qp,
    const double *g_qp,
    double lip,
    double prev_pl,
    double pl_cap,
    double max_step,
    double ec_cap,
    int iters,
    double *u_io
) {
    const int m = 2 * n_p;
    if (n_p < 1 || m > 64) {
        return -1;
    }
    double y_acc[64], u_next[64];
    project_mpc_c(n_p, u_io, prev_pl, pl_cap, max_step, ec_cap);
    for (int i = 0; i < m; ++i) {
        y_acc[i] = u_io[i];
    }
    double t_nes = 1.0;
    const double inv_lip = 1.0 / max_d(lip, 1.0e-9);
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < m; ++i) {
            double grad_i = g_qp[i];
            const double *row = H_qp + (size_t)i * (size_t)m;
            for (int j = 0; j < m; ++j) {
                grad_i += row[j] * y_acc[j];
            }
            u_next[i] = y_acc[i] - grad_i * inv_lip;
        }
        project_mpc_c(n_p, u_next, prev_pl, pl_cap, max_step, ec_cap);
        double t_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_nes * t_nes));
        double beta = (t_nes - 1.0) / t_next;
        for (int i = 0; i < m; ++i) {
            y_acc[i] = u_next[i] + beta * (u_next[i] - u_io[i]);
            u_io[i] = u_next[i];
        }
        t_nes = t_next;
    }
    return 0;
}
