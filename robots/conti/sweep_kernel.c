#include <math.h>
#include <stddef.h>
#include <string.h>
#include <mujoco/mujoco.h>

static int finite_vector(const mjtNum *values, int count) {
    for (int i = 0; i < count; ++i) {
        if (!isfinite(values[i])) {
            return 0;
        }
    }
    return 1;
}

// A sample is evaluated at integrated qpos. Contacts and warnings come from
// the step that led to that state, as in the archived diagnostic runner.
int advance(const mjModel *model, mjData *data, mjData *scratch,
            const int *slides, int slide_count, double knee, double cubic,
            const int *sites, int site_count, int tcp, int floor, const double *origin,
            const double *command, int count, int observe_initial,
            int check, double angle_limit, double *xyz, double *site_axes, unsigned char *flags) {
    if (!observe_initial) {
        memcpy(data->ctrl, command, model->nu * sizeof(mjtNum));
    }
    for (int step = 0; step < count; ++step) {
        if (!observe_initial) {
            if (slide_count) {
                memset(data->qfrc_applied, 0, model->nv * sizeof(mjtNum));
            }
            for (int slide = 0; slide < slide_count; ++slide) {
                int qpos = slides[2 * slide];
                int dof = slides[2 * slide + 1];
                double extension = data->qpos[qpos] - model->qpos0[qpos];
                double over = fabs(extension) - knee;
                if (over > 0) {
                    data->qfrc_applied[dof] = -copysign(cubic * pow(over, 3.0), extension);
                }
            }
            mj_step(model, data);
        }
        memcpy(scratch->qpos, data->qpos, model->nq * sizeof(mjtNum));
        mj_kinematics(model, scratch);
        const mjtNum *tcp_position = scratch->site_xpos + 3 * tcp;
        double *position = xyz + 3 * step;
        for (int axis = 0; axis < 3; ++axis) {
            position[axis] = tcp_position[axis] - origin[axis];
        }
        double *axes = site_axes + 3 * site_count * step;
        for (int site = 0; site < site_count; ++site) {
            const mjtNum *matrix = scratch->site_xmat + 9 * sites[site];
            for (int axis = 0; axis < 3; ++axis) {
                axes[3 * site + axis] = matrix[3 * axis + 2];
            }
        }
        if (!check) {
            continue;
        }
        unsigned char invalid = 0;
        if (!finite_vector(position, 3) || !finite_vector(data->qpos, model->nq) ||
            !finite_vector(data->qvel, model->nv)) {
            invalid |= 1;
        }
        for (int warning = 0; warning < mjNWARNING; ++warning) {
            if (data->warning[warning].number || scratch->warning[warning].number) {
                invalid |= 2;
            }
        }
        for (int contact = 0; contact < data->ncon; ++contact) {
            if (data->contact[contact].geom1 == floor || data->contact[contact].geom2 == floor) {
                invalid |= 4;
                break;
            }
        }
        flags[step] = invalid;
        if (invalid) {
            return step + 1;
        }
        // End the block close to the strict limit. NumPy still decides the
        // verdict using the same acos and reduction as the archived runner.
        if (angle_limit > 0) {
            double total = 0;
            for (int module = 0; module < site_count - 1; ++module) {
                const double *first = axes + 3 * module;
                const double *second = first + 3;
                double dot = (first[0] * second[0] + first[2] * second[2]) +
                    first[1] * second[1];
                total += acos(fmax(-1.0, fmin(1.0, dot)));
            }
            if (total >= angle_limit) {
                return step + 1;
            }
        }
    }
    return count;
}

// Calibration uses the fixed command already set on data. All checks still
// run at physics rate, while the return value records a contiguous quiet hold.
int calibrate_load(const mjModel *model, mjData *data, mjData *scratch,
                   const int *slides, int slide_count, double knee, double cubic,
                   const int *sites, int site_count, int tcp, int floor,
                   const double *origin, const double *speed_limits, int stride,
                   double *ring, double *result) {
    const double dt = model->opt.timestep;
    const int local = slide_count != 0;
    const int window = (int)lround(0.1 / dt);
    const int deadline = (int)lround((local ? 7.0 : 7.1) / dt);
    double previous[3], origin_hold[3], velocity[6];
    double peak = 0, drift_sq = 0, minimum = INFINITY;
    int quiet = -1, settled = -1, step;
    int passed = 0;
    memcpy(previous, data->site_xpos + 3 * tcp, sizeof(previous));
    for (step = 1; step <= deadline + (local ? window : 0); ++step) {
        if (local) {
            memset(data->qfrc_applied, 0, model->nv * sizeof(mjtNum));
            for (int i = 0; i < slide_count; ++i) {
                const int qpos = slides[2 * i];
                const int dof = slides[2 * i + 1];
                const double extension = data->qpos[qpos] - model->qpos0[qpos];
                const double over = fabs(extension) - knee;
                if (over > 0) {
                    data->qfrc_applied[dof] = -copysign(cubic * pow(over, 3.0), extension);
                }
            }
        }
        mj_step(model, data);
        if (local) {
            mj_forward(model, data);
        } else {
            memcpy(scratch->qpos, data->qpos, model->nq * sizeof(mjtNum));
            mj_kinematics(model, scratch);
        }
        const mjData *geometry = local ? data : scratch;
        const double *xyz = geometry->site_xpos + 3 * tcp;
        if (!finite_vector(xyz, 3) || !finite_vector(data->qpos, model->nq) ||
            !finite_vector(data->qvel, model->nv)) {
            goto finish;
        }
        minimum = fmin(minimum, xyz[2] - origin[2]);
        for (int i = 0; i < mjNWARNING; ++i) {
            if (data->warning[i].number) {
                goto finish;
            }
        }
        for (int i = 0; i < data->ncon; ++i) {
            if (data->contact[i].geom1 == floor || data->contact[i].geom2 == floor) {
                goto finish;
            }
        }
        double total = 0;
        for (int i = 0; i < site_count - 1; ++i) {
            const double *a = geometry->site_xmat + 9 * sites[i];
            const double *b = geometry->site_xmat + 9 * sites[i + 1];
            const double dot = (a[2] * b[2] + a[8] * b[8]) + a[5] * b[5];
            total += acos(fmax(-1.0, fmin(1.0, dot))) * (180.0 / acos(-1.0));
        }
        peak = fmax(peak, total);
        if (total >= 180) {
            goto finish;
        }
        if (local && settled >= 0) {
            double displacement = 0;
            for (int i = 0; i < 3; ++i) {
                const double delta = xyz[i] - origin_hold[i];
                displacement += delta * delta;
            }
            drift_sq = fmax(drift_sq, displacement);
            if (step - settled == window) {
                passed = drift_sq <= 1e-6;
                goto finish;
            }
            continue;
        }
        if (!local && settled >= 0) {
            continue;
        }
        if (local && quiet < 0 && step % stride && step < deadline) {
            continue;
        }
        double speed_sq = 0;
        if (local) {
            mj_objectVelocity(model, data, mjOBJ_SITE, tcp, velocity, 0);
        }
        for (int i = 0; i < 3; ++i) {
            const double speed = local ? velocity[3 + i] : (xyz[i] - previous[i]) / dt;
            speed_sq += speed * speed;
            previous[i] = xyz[i];
        }
        int still = speed_sq < .004 * .004;
        for (int i = 0; still && i < model->nv; ++i) {
            still = fabs(data->qvel[i]) < speed_limits[i];
        }
        if (!still) {
            quiet = -1;
        } else {
            if (quiet < 0) {
                quiet = step;
            }
            memcpy(ring + 3 * (step % (window + 1)), xyz, sizeof(previous));
            if (step - quiet >= window) {
                if (local) {
                    settled = step;
                    memcpy(origin_hold, xyz, sizeof(origin_hold));
                } else {
                    const double *start = ring + 3 * (quiet % (window + 1));
                    double max_drift_sq = 0;
                    for (int i = 0; i <= window; ++i) {
                        const double *sample = ring + 3 * i;
                        double displacement = 0;
                        for (int j = 0; j < 3; ++j) {
                            const double delta = sample[j] - start[j];
                            displacement += delta * delta;
                        }
                        max_drift_sq = fmax(max_drift_sq, displacement);
                    }
                    if (max_drift_sq <= 1e-6) {
                        settled = step;
                    } else {
                        ++quiet;
                    }
                }
            }
        }
        if (local && step >= deadline && settled < 0) {
            goto finish;
        }
    }
    --step;
    passed = !local && settled >= 0;
finish:
    result[0] = peak;
    result[1] = step * dt;
    result[2] = minimum;
    return passed;
}
