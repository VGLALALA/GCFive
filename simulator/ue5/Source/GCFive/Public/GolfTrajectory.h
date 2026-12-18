#pragma once

#include "CoreMinimal.h"

/** Launch and conditions, SI units. Right is positive. */
struct FGolfShotInput
{
	double BallSpeedMps = 74.66;
	double LaunchAngleDeg = 10.9;
	double DirectionDeg = 0.0;
	double TotalSpinRpm = 2686.0;
	double SpinAxisDeg = 0.0;
	double TemperatureC = 25.0;
	double Humidity = 0.5;
	double AltitudeM = 0.0;
	double WindMps = 0.0;
	/** 0 headwind, 90 from the right, 180 tailwind. */
	double WindFromDeg = 0.0;
	double Firmness = 0.5;
	double Moisture = 0.0;
	double PointStepS = 0.005;
	/** Green speed in feet. Used on a green only; 0 takes the model's 10 ft. */
	double StimpFt = 0.0;
	/** 0 green, 1 fairway, 2 tee, 3 light rough, 4 rough, 5 bunker, 6 cart path. */
	int32 Surface = 1;
};

struct FGolfPathPoint
{
	double Time = 0.0;
	/** Unreal axes in cm: X downrange, Y right, Z up, origin at the tee. */
	FVector Position = FVector::ZeroVector;
	/** Rotation vector for FQuat in Unreal's left-handed axes, rad/s. */
	FVector Spin = FVector::ZeroVector;
	double SpeedMps = 0.0;
};

struct FGolfShotResult
{
	double CarryM = 0.0;
	double TotalM = 0.0;
	double CarryLateralM = 0.0;
	double TotalLateralM = 0.0;
	double CurveM = 0.0;
	double ApexM = 0.0;
	double HangTimeS = 0.0;
	double LandingAngleDeg = 0.0;
	double LandingSpeedMps = 0.0;
	double LandingSpinRpm = 0.0;
	double RestTimeS = 0.0;
	int32 Bounces = 0;
	double CarryDownrangeM = 0.0;
	double TotalDownrangeM = 0.0;
	double RollM = 0.0;
	double TotalMinM = 0.0;
	double TotalMaxM = 0.0;
	double ApexTimeS = 0.0;
	double ApexDownrangeM = 0.0;
	double AirDensity = 0.0;
	double AirViscosity = 0.0;
	double AirPressurePa = 0.0;
	bool bStillRolling = false;
	/** Bits as in GolfMetrics::warnings: the flight left the range the model was measured in. */
	uint32 Warnings = 0;
	TArray<FGolfPathPoint> Path;

	/** The state at a time, held at the ends. */
	FGolfPathPoint At(double Time) const;
	FVector PositionAt(double Time) const { return At(Time).Position; }
};

namespace GolfTrajectory
{
	/** Runs the Rust model. On failure returns false and fills OutError. */
	GCFIVE_API bool Simulate(const FGolfShotInput& Input, FGolfShotResult& Out, FString& OutError);
}
