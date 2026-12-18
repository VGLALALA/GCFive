/* C interface to the GCFive Rust trajectory model. Keep in step with src/lib.rs. */
#pragma once
#include <stddef.h>
#include <stdint.h>

#define GOLF_ABI_VERSION 3u

#ifdef __cplusplus
extern "C" {
#endif

/* SI units. Right is positive for hla, axis and every lateral value. */
typedef struct GolfShot {
    double ball_speed_mps;
    double vla_deg;
    double hla_deg;
    double total_spin_rpm;
    double spin_axis_deg;
    double temperature_c;
    double humidity; /* 0 to 1 */
    double altitude_m;
    double wind_mps;
    double wind_from_deg; /* 0 = headwind, 90 = from the right, 180 = tailwind */
    double firmness;      /* 0 to 1 */
    double moisture;      /* 0 to 1 */
    double point_dt_s;
    double stimp_ft; /* green speed, 3 to 16; 0 = the surface keeps its own rolling resistance */
    int32_t surface; /* 0 green, 1 fairway, 2 tee, 3 light rough, 4 rough, 5 bunker, 6 cart path */
    int32_t reserved;
} GolfShot;

typedef struct GolfMetrics {
    double carry_m;
    double total_m;
    double carry_lateral_m;
    double total_lateral_m;
    double curve_m;
    double apex_m;
    double hang_time_s;
    double landing_angle_deg;
    double landing_speed_mps;
    double landing_spin_rpm;
    double rest_time_s;
    uint64_t bounce_count;
    double carry_downrange_m;
    double total_downrange_m;
    double roll_m;
    double total_min_m;
    double total_max_m;
    double apex_time_s;
    double apex_downrange_m;
    double air_density_kg_m3;
    double air_viscosity_pa_s;
    double station_pressure_pa;
    uint32_t still_rolling; /* 1 if the ball still rolled when the time limit was reached */
    uint32_t warnings;      /* bits: 1 Reynolds low, 2 Reynolds high, 4 spin ratio high,
                               8 spin ratio low, 16 reverse Magnus risk */
} GolfMetrics;

typedef struct GolfPoint {
    double t_s;
    double downrange_m;
    double right_m;
    double height_m;
    double spin_x_rpm; /* right-handed spin vector, components along downrange, right, up */
    double spin_right_rpm;
    double spin_z_rpm;
    double speed_mps;
    int32_t phase; /* 0 flight, 1 bounce, 2 roll, 3 rest */
    int32_t reserved;
} GolfPoint;

uint32_t golf_abi_version(void);
/* Returns 0 on success. Otherwise writes a NUL-terminated UTF-8 message to error.
   On success release the points with golf_points_free. */
int32_t golf_simulate(const GolfShot* shot, GolfMetrics* metrics, GolfPoint** points,
                      size_t* point_count, char* error, size_t error_size);
void golf_points_free(GolfPoint* points, size_t point_count);

#ifdef __cplusplus
}
#endif
