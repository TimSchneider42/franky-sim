/*
 * Kinematics and dynamics model library for the simulated Franka robot.
 *
 * libfranka < 0.18 (robot server versions < 10) does not compute the robot model itself. Instead,
 * it downloads a shared library from the robot (LoadModelLibrary command), loads it with dlopen
 * and calls the functions below. This file implements the same C ABI for the simulated robot, so
 * that the model the client sees matches the URDF the simulation uses.
 *
 * The robot-specific parameters (joint placements, link inertias) are generated from the URDF and
 * included from fcimodels_params.h, see franky_sim/model_library/__init__.py.
 *
 * Conventions (identical to libfranka):
 *   - All matrices are column-major.
 *   - Frames J1..J7 are the joint (link) frames, J8 is the flange, J9 is the end effector given by
 *     F_T_EE.
 *   - O_J_Ji is the zero Jacobian of frame i: [linear; angular] velocity in the base frame.
 *   - Ji_J_Ji is the body Jacobian of frame i: [linear; angular] velocity expressed in frame i.
 *   - M_NE, c_NE and g_NE include a load attached to the flange (mass m_load, center of mass
 *     F_x_Cload in the flange frame, inertia I_load about the center of mass).
 *   - g_NE returns the torques compensating gravity for the given gravity vector g_earth
 *     (usually {0, 0, -9.81}).
 *
 * The library only depends on libm.
 */

#include <math.h>
#include <string.h>

#include "fcimodels_params.h"

#if defined(_WIN32)
#define FCI_EXPORT __declspec(dllexport)
#else
#define FCI_EXPORT __attribute__((visibility("default")))
#endif

#define N_JOINTS 7

/* ---------------------------------------------------------------------------------------------
 * Small 3D helpers. Rotation matrices are stored row-major as R[row][col] internally.
 * ------------------------------------------------------------------------------------------- */

typedef struct {
  double R[3][3];
  double p[3];
} Transform;

static void tf_identity(Transform* t) {
  memset(t, 0, sizeof(*t));
  t->R[0][0] = t->R[1][1] = t->R[2][2] = 1.0;
}

/* out = a * b */
static void tf_mul(const Transform* a, const Transform* b, Transform* out) {
  Transform r;
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      r.R[i][j] = a->R[i][0] * b->R[0][j] + a->R[i][1] * b->R[1][j] + a->R[i][2] * b->R[2][j];
    }
    r.p[i] = a->R[i][0] * b->p[0] + a->R[i][1] * b->p[1] + a->R[i][2] * b->p[2] + a->p[i];
  }
  *out = r;
}

/* Transform of joint i (0-based) relative to its parent for joint angle q. */
static void joint_transform(int i, double q, Transform* out) {
  const double c = cos(q), s = sin(q);
  /* origin * Rz(q) */
  for (int r = 0; r < 3; ++r) {
    const double a = kJointOriginR[i][r][0], b = kJointOriginR[i][r][1];
    out->R[r][0] = a * c + b * s;
    out->R[r][1] = -a * s + b * c;
    out->R[r][2] = kJointOriginR[i][r][2];
    out->p[r] = kJointOriginP[i][r];
  }
}

static void flange_transform(Transform* out) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out->R[r][c] = kFlangeR[r][c];
    }
    out->p[r] = kFlangeP[r];
  }
}

static void tf_from_colmajor(const double m[16], Transform* out) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out->R[r][c] = m[c * 4 + r];
    }
    out->p[r] = m[12 + r];
  }
}

static void tf_to_colmajor(const Transform* t, double out[16]) {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      out[c * 4 + r] = t->R[r][c];
    }
    out[12 + r] = t->p[r];
    out[r * 4 + 3] = 0.0;
  }
  out[15] = 1.0;
}

static void cross(const double a[3], const double b[3], double out[3]) {
  const double r0 = a[1] * b[2] - a[2] * b[1];
  const double r1 = a[2] * b[0] - a[0] * b[2];
  const double r2 = a[0] * b[1] - a[1] * b[0];
  out[0] = r0;
  out[1] = r1;
  out[2] = r2;
}

/* out = R * v */
static void rot(const double R[3][3], const double v[3], double out[3]) {
  double r[3];
  for (int i = 0; i < 3; ++i) {
    r[i] = R[i][0] * v[0] + R[i][1] * v[1] + R[i][2] * v[2];
  }
  memcpy(out, r, sizeof(r));
}

/* out = R^T * v */
static void rot_t(const double R[3][3], const double v[3], double out[3]) {
  double r[3];
  for (int i = 0; i < 3; ++i) {
    r[i] = R[0][i] * v[0] + R[1][i] * v[1] + R[2][i] * v[2];
  }
  memcpy(out, r, sizeof(r));
}

/* out = I * v, I given as row-major 3x3 */
static void mat3_vec(const double I[3][3], const double v[3], double out[3]) { rot(I, v, out); }

/* ---------------------------------------------------------------------------------------------
 * Kinematics
 * ------------------------------------------------------------------------------------------- */

/*
 * Computes the absolute transforms of frames 1..n (n <= 9). frames[k] holds frame k+1.
 * Frame 8 is the flange, frame 9 the end effector (requires F_T_EE).
 */
static void forward_kinematics(const double* q, const double* F_T_EE, int n, Transform* frames) {
  Transform current;
  tf_identity(&current);
  for (int i = 0; i < n && i < N_JOINTS; ++i) {
    Transform local;
    joint_transform(i, q[i], &local);
    tf_mul(&current, &local, &current);
    frames[i] = current;
  }
  if (n >= 8) {
    Transform local;
    flange_transform(&local);
    tf_mul(&current, &local, &current);
    frames[7] = current;
  }
  if (n >= 9) {
    Transform local;
    tf_from_colmajor(F_T_EE, &local);
    tf_mul(&current, &local, &current);
    frames[8] = current;
  }
}

static const double kZeroQ[N_JOINTS] = {0.0};
static const double kIdentity16[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};

static void pose(int frame, const double* q, const double* F_T_EE, double out[16]) {
  Transform frames[9];
  forward_kinematics(q ? q : kZeroQ, F_T_EE ? F_T_EE : kIdentity16, frame, frames);
  tf_to_colmajor(&frames[frame - 1], out);
}

/* Zero Jacobian (body == 0) or body Jacobian (body == 1) of the given frame (1..9). */
static void jacobian(int frame, const double* q, const double* F_T_EE, int body, double out[42]) {
  Transform frames[9];
  forward_kinematics(q ? q : kZeroQ, F_T_EE ? F_T_EE : kIdentity16, frame, frames);
  const Transform* target = &frames[frame - 1];
  memset(out, 0, 42 * sizeof(double));
  const int n_active = frame < N_JOINTS ? frame : N_JOINTS;
  for (int j = 0; j < n_active; ++j) {
    double z[3] = {frames[j].R[0][2], frames[j].R[1][2], frames[j].R[2][2]};
    double d[3] = {target->p[0] - frames[j].p[0], target->p[1] - frames[j].p[1],
                   target->p[2] - frames[j].p[2]};
    double v[3];
    cross(z, d, v);
    if (body) {
      rot_t(target->R, v, v);
      rot_t(target->R, z, z);
    }
    for (int r = 0; r < 3; ++r) {
      out[j * 6 + r] = v[r];
      out[j * 6 + 3 + r] = z[r];
    }
  }
}

/* ---------------------------------------------------------------------------------------------
 * Dynamics (recursive Newton-Euler)
 * ------------------------------------------------------------------------------------------- */

typedef struct {
  double m;
  double c[3];     /* center of mass in link frame */
  double I[3][3];  /* inertia about the center of mass, in link frame orientation */
} Inertia;

/* Returns the link inertias with the load merged into the last link. */
static void link_inertias(const double* I_load,
                          double m_load,
                          const double* F_x_Cload,
                          Inertia links[N_JOINTS]) {
  for (int i = 0; i < N_JOINTS; ++i) {
    links[i].m = kLinkMass[i];
    for (int r = 0; r < 3; ++r) {
      links[i].c[r] = kLinkCom[i][r];
      for (int c = 0; c < 3; ++c) {
        links[i].I[r][c] = kLinkInertia[i][r][c];
      }
    }
  }
  if (m_load == 0.0 && (I_load == NULL || (I_load[0] == 0.0 && I_load[4] == 0.0 &&
                                           I_load[8] == 0.0))) {
    return;
  }

  /* Express the load in the frame of the last link (flange is rigidly attached to it). */
  Transform flange;
  flange_transform(&flange);
  double c_load[3] = {0.0, 0.0, 0.0};
  if (F_x_Cload != NULL) {
    memcpy(c_load, F_x_Cload, sizeof(c_load));
  }
  rot(flange.R, c_load, c_load);
  for (int r = 0; r < 3; ++r) {
    c_load[r] += flange.p[r];
  }
  double Il[3][3] = {{0}};
  if (I_load != NULL) {
    double tmp[3][3];
    /* I_load is column-major; tmp = R * I_load * R^T */
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        tmp[r][c] = 0.0;
        for (int k = 0; k < 3; ++k) {
          tmp[r][c] += flange.R[r][k] * I_load[c * 3 + k];
        }
      }
    }
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        Il[r][c] = 0.0;
        for (int k = 0; k < 3; ++k) {
          Il[r][c] += tmp[r][k] * flange.R[c][k];
        }
      }
    }
  }

  Inertia* last = &links[N_JOINTS - 1];
  const double m_total = last->m + m_load;
  if (m_total <= 0.0) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        last->I[r][c] += Il[r][c];
      }
    }
    return;
  }
  double c_total[3];
  for (int r = 0; r < 3; ++r) {
    c_total[r] = (last->m * last->c[r] + m_load * c_load[r]) / m_total;
  }
  double I_total[3][3];
  const double* coms[2] = {last->c, c_load};
  const double masses[2] = {last->m, m_load};
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      I_total[r][c] = last->I[r][c] + Il[r][c];
    }
  }
  /* Parallel axis theorem for both bodies w.r.t. the combined center of mass. */
  for (int b = 0; b < 2; ++b) {
    double d[3] = {coms[b][0] - c_total[0], coms[b][1] - c_total[1], coms[b][2] - c_total[2]};
    const double dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        I_total[r][c] += masses[b] * ((r == c ? dd : 0.0) - d[r] * d[c]);
      }
    }
  }
  last->m = m_total;
  memcpy(last->c, c_total, sizeof(c_total));
  memcpy(last->I, I_total, sizeof(I_total));
}

/*
 * Inverse dynamics tau = M(q) ddq + C(q, dq) dq - J^T m g, where base_acc = -g is the linear
 * acceleration of the base frame.
 */
static void rnea(const double* q,
                 const double* dq,
                 const double* ddq,
                 const double base_acc[3],
                 const Inertia links[N_JOINTS],
                 double tau[N_JOINTS]) {
  Transform local[N_JOINTS];
  double w[N_JOINTS][3], dw[N_JOINTS][3], a[N_JOINTS][3];
  double F[N_JOINTS][3], N[N_JOINTS][3];

  double w_prev[3] = {0, 0, 0}, dw_prev[3] = {0, 0, 0};
  double a_prev[3] = {base_acc[0], base_acc[1], base_acc[2]};

  for (int i = 0; i < N_JOINTS; ++i) {
    joint_transform(i, q[i], &local[i]);
    const double qd = dq ? dq[i] : 0.0;
    const double qdd = ddq ? ddq[i] : 0.0;
    const double* p = local[i].p;

    /* Linear acceleration of the origin of frame i, expressed in the parent frame */
    double t1[3], t2[3], acc[3];
    cross(dw_prev, p, t1);
    cross(w_prev, p, t2);
    cross(w_prev, t2, t2);
    for (int r = 0; r < 3; ++r) {
      acc[r] = a_prev[r] + t1[r] + t2[r];
    }
    rot_t(local[i].R, acc, a[i]);

    /* Angular velocity and acceleration, expressed in frame i */
    double w_par[3], dw_par[3];
    rot_t(local[i].R, w_prev, w_par);
    rot_t(local[i].R, dw_prev, dw_par);
    w[i][0] = w_par[0];
    w[i][1] = w_par[1];
    w[i][2] = w_par[2] + qd;
    const double z_qd[3] = {0.0, 0.0, qd};
    double coupling[3];
    cross(w_par, z_qd, coupling);
    dw[i][0] = dw_par[0] + coupling[0];
    dw[i][1] = dw_par[1] + coupling[1];
    dw[i][2] = dw_par[2] + coupling[2] + qdd;

    /* Forces at the center of mass */
    double ac[3];
    cross(dw[i], links[i].c, t1);
    cross(w[i], links[i].c, t2);
    cross(w[i], t2, t2);
    for (int r = 0; r < 3; ++r) {
      ac[r] = a[i][r] + t1[r] + t2[r];
      F[i][r] = links[i].m * ac[r];
    }
    double Iw[3], Idw[3];
    mat3_vec(links[i].I, w[i], Iw);
    mat3_vec(links[i].I, dw[i], Idw);
    cross(w[i], Iw, t1);
    for (int r = 0; r < 3; ++r) {
      N[i][r] = Idw[r] + t1[r];
    }

    memcpy(w_prev, w[i], sizeof(w_prev));
    memcpy(dw_prev, dw[i], sizeof(dw_prev));
    memcpy(a_prev, a[i], sizeof(a_prev));
  }

  double f_next[3] = {0, 0, 0}, n_next[3] = {0, 0, 0};
  for (int i = N_JOINTS - 1; i >= 0; --i) {
    double f[3], n[3], t1[3], t2[3];
    double f_child[3] = {0, 0, 0}, n_child[3] = {0, 0, 0};
    if (i + 1 < N_JOINTS) {
      rot(local[i + 1].R, f_next, f_child);
      rot(local[i + 1].R, n_next, n_child);
      cross(local[i + 1].p, f_child, t2);
    } else {
      t2[0] = t2[1] = t2[2] = 0.0;
    }
    cross(links[i].c, F[i], t1);
    for (int r = 0; r < 3; ++r) {
      f[r] = F[i][r] + f_child[r];
      n[r] = N[i][r] + n_child[r] + t1[r] + t2[r];
    }
    tau[i] = n[2];
    memcpy(f_next, f, sizeof(f));
    memcpy(n_next, n, sizeof(n));
  }
}

/* ---------------------------------------------------------------------------------------------
 * Exported API (libfcimodels ABI)
 * ------------------------------------------------------------------------------------------- */

FCI_EXPORT void O_T_J1(const double q[7], double out[16]) { pose(1, q, NULL, out); }
FCI_EXPORT void O_T_J2(const double q[7], double out[16]) { pose(2, q, NULL, out); }
FCI_EXPORT void O_T_J3(const double q[7], double out[16]) { pose(3, q, NULL, out); }
FCI_EXPORT void O_T_J4(const double q[7], double out[16]) { pose(4, q, NULL, out); }
FCI_EXPORT void O_T_J5(const double q[7], double out[16]) { pose(5, q, NULL, out); }
FCI_EXPORT void O_T_J6(const double q[7], double out[16]) { pose(6, q, NULL, out); }
FCI_EXPORT void O_T_J7(const double q[7], double out[16]) { pose(7, q, NULL, out); }
FCI_EXPORT void O_T_J8(const double q[7], double out[16]) { pose(8, q, NULL, out); }
FCI_EXPORT void O_T_J9(const double q[7], const double F_T_EE[16], double out[16]) {
  pose(9, q, F_T_EE, out);
}

FCI_EXPORT void O_J_J1(double out[42]) { jacobian(1, NULL, NULL, 0, out); }
FCI_EXPORT void O_J_J2(const double q[7], double out[42]) { jacobian(2, q, NULL, 0, out); }
FCI_EXPORT void O_J_J3(const double q[7], double out[42]) { jacobian(3, q, NULL, 0, out); }
FCI_EXPORT void O_J_J4(const double q[7], double out[42]) { jacobian(4, q, NULL, 0, out); }
FCI_EXPORT void O_J_J5(const double q[7], double out[42]) { jacobian(5, q, NULL, 0, out); }
FCI_EXPORT void O_J_J6(const double q[7], double out[42]) { jacobian(6, q, NULL, 0, out); }
FCI_EXPORT void O_J_J7(const double q[7], double out[42]) { jacobian(7, q, NULL, 0, out); }
FCI_EXPORT void O_J_J8(const double q[7], double out[42]) { jacobian(8, q, NULL, 0, out); }
FCI_EXPORT void O_J_J9(const double q[7], const double F_T_EE[16], double out[42]) {
  jacobian(9, q, F_T_EE, 0, out);
}

FCI_EXPORT void Ji_J_J1(double out[42]) { jacobian(1, NULL, NULL, 1, out); }
FCI_EXPORT void Ji_J_J2(const double q[7], double out[42]) { jacobian(2, q, NULL, 1, out); }
FCI_EXPORT void Ji_J_J3(const double q[7], double out[42]) { jacobian(3, q, NULL, 1, out); }
FCI_EXPORT void Ji_J_J4(const double q[7], double out[42]) { jacobian(4, q, NULL, 1, out); }
FCI_EXPORT void Ji_J_J5(const double q[7], double out[42]) { jacobian(5, q, NULL, 1, out); }
FCI_EXPORT void Ji_J_J6(const double q[7], double out[42]) { jacobian(6, q, NULL, 1, out); }
FCI_EXPORT void Ji_J_J7(const double q[7], double out[42]) { jacobian(7, q, NULL, 1, out); }
FCI_EXPORT void Ji_J_J8(const double q[7], double out[42]) { jacobian(8, q, NULL, 1, out); }
FCI_EXPORT void Ji_J_J9(const double q[7], const double F_T_EE[16], double out[42]) {
  jacobian(9, q, F_T_EE, 1, out);
}

FCI_EXPORT void M_NE(const double q[7],
                     const double I_load[9],
                     double m_load,
                     const double F_x_Cload[3],
                     double out[49]) {
  Inertia links[N_JOINTS];
  link_inertias(I_load, m_load, F_x_Cload, links);
  const double zero[3] = {0.0, 0.0, 0.0};
  for (int j = 0; j < N_JOINTS; ++j) {
    double ddq[N_JOINTS] = {0.0};
    double tau[N_JOINTS];
    ddq[j] = 1.0;
    rnea(q, NULL, ddq, zero, links, tau);
    for (int i = 0; i < N_JOINTS; ++i) {
      out[j * N_JOINTS + i] = tau[i];
    }
  }
  /* Enforce exact symmetry */
  for (int i = 0; i < N_JOINTS; ++i) {
    for (int j = i + 1; j < N_JOINTS; ++j) {
      const double v = 0.5 * (out[j * N_JOINTS + i] + out[i * N_JOINTS + j]);
      out[j * N_JOINTS + i] = out[i * N_JOINTS + j] = v;
    }
  }
}

FCI_EXPORT void c_NE(const double q[7],
                     const double dq[7],
                     const double I_load[9],
                     double m_load,
                     const double F_x_Cload[3],
                     double out[7]) {
  Inertia links[N_JOINTS];
  link_inertias(I_load, m_load, F_x_Cload, links);
  const double zero[3] = {0.0, 0.0, 0.0};
  rnea(q, dq, NULL, zero, links, out);
}

FCI_EXPORT void g_NE(const double q[7],
                     const double g_earth[3],
                     double m_load,
                     const double F_x_Cload[3],
                     double out[7]) {
  Inertia links[N_JOINTS];
  link_inertias(NULL, m_load, F_x_Cload, links);
  const double base_acc[3] = {-g_earth[0], -g_earth[1], -g_earth[2]};
  rnea(q, NULL, NULL, base_acc, links, out);
}
