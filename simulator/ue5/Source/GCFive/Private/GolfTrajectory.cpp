#include "GolfTrajectory.h"

#include "Algo/BinarySearch.h"
#include "GCFive.h"
#include "golf_trajectory_ffi.h"

static_assert(sizeof(GolfShot) == 120 && sizeof(GolfMetrics) == 184 && sizeof(GolfPoint) == 72,
	"Layouts must match Native/src/lib.rs");

FGolfPathPoint FGolfShotResult::At(double Time) const
{
	if (Path.IsEmpty())
	{
		return FGolfPathPoint();
	}
	const int32 Next = Algo::UpperBoundBy(Path, Time, &FGolfPathPoint::Time);
	if (Next == 0 || Next == Path.Num())
	{
		return Next == 0 ? Path[0] : Path.Last();
	}
	const FGolfPathPoint& A = Path[Next - 1];
	const FGolfPathPoint& B = Path[Next];
	const double F = (Time - A.Time) / (B.Time - A.Time);
	FGolfPathPoint P;
	P.Time = Time;
	P.Position = FMath::Lerp(A.Position, B.Position, F);
	P.Spin = FMath::Lerp(A.Spin, B.Spin, F);
	P.SpeedMps = FMath::Lerp(A.SpeedMps, B.SpeedMps, F);
	return P;
}

bool GolfTrajectory::Simulate(const FGolfShotInput& In, FGolfShotResult& Out, FString& OutError)
{
	Out = FGolfShotResult();
	if (!IsTrajectoryLibraryReady())
	{
		OutError = TEXT("the trajectory library is not loaded");
		return false;
	}
	GolfShot Shot = {};
	Shot.ball_speed_mps = In.BallSpeedMps;
	Shot.vla_deg = In.LaunchAngleDeg;
	Shot.hla_deg = In.DirectionDeg;
	Shot.total_spin_rpm = In.TotalSpinRpm;
	Shot.spin_axis_deg = In.SpinAxisDeg;
	Shot.temperature_c = In.TemperatureC;
	Shot.humidity = In.Humidity;
	Shot.altitude_m = In.AltitudeM;
	Shot.wind_mps = In.WindMps;
	Shot.wind_from_deg = In.WindFromDeg;
	Shot.firmness = In.Firmness;
	Shot.moisture = In.Moisture;
	Shot.point_dt_s = In.PointStepS;
	Shot.surface = In.Surface;
	Shot.stimp_ft = In.Surface == 0 ? In.StimpFt : 0.0;

	GolfMetrics M = {};
	GolfPoint* Points = nullptr;
	size_t Count = 0;
	char Error[512] = {};
	if (golf_simulate(&Shot, &M, &Points, &Count, Error, sizeof(Error)) != 0)
	{
		OutError = UTF8_TO_TCHAR(Error);
		return false;
	}

	Out.CarryM = M.carry_m;
	Out.TotalM = M.total_m;
	Out.CarryLateralM = M.carry_lateral_m;
	Out.TotalLateralM = M.total_lateral_m;
	Out.CurveM = M.curve_m;
	Out.ApexM = M.apex_m;
	Out.HangTimeS = M.hang_time_s;
	Out.LandingAngleDeg = M.landing_angle_deg;
	Out.LandingSpeedMps = M.landing_speed_mps;
	Out.LandingSpinRpm = M.landing_spin_rpm;
	Out.RestTimeS = M.rest_time_s;
	Out.Bounces = static_cast<int32>(M.bounce_count);
	Out.CarryDownrangeM = M.carry_downrange_m;
	Out.TotalDownrangeM = M.total_downrange_m;
	Out.RollM = M.roll_m;
	Out.TotalMinM = M.total_min_m;
	Out.TotalMaxM = M.total_max_m;
	Out.ApexTimeS = M.apex_time_s;
	Out.ApexDownrangeM = M.apex_downrange_m;
	Out.AirDensity = M.air_density_kg_m3;
	Out.AirViscosity = M.air_viscosity_pa_s;
	Out.AirPressurePa = M.station_pressure_pa;
	Out.bStillRolling = M.still_rolling != 0;
	Out.Warnings = M.warnings;
	Out.Path.Reserve(static_cast<int32>(Count));
	constexpr double RpmToRad = UE_DOUBLE_PI / 30.0;
	for (size_t i = 0; i < Count; ++i)
	{
		const GolfPoint& P = Points[i];
		FGolfPathPoint& Q = Out.Path.AddDefaulted_GetRef();
		Q.Time = P.t_s;
		Q.SpeedMps = P.speed_mps;
		Q.Position = FVector(P.downrange_m, P.right_m, P.height_m) * 100.0;
		// Spin is an axial vector: going from right-handed to left-handed axes flips its sign.
		Q.Spin = FVector(P.spin_x_rpm, P.spin_right_rpm, P.spin_z_rpm) * -RpmToRad;
	}
	golf_points_free(Points, Count);
	return true;
}
