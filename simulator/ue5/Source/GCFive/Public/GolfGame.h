#pragma once

#include "CoreMinimal.h"
#include "GolfTrajectory.h"

/** Hit to the flag: which green and where the hole is cut. */
struct FGolfGame
{
	bool bOn = false;
	/** Index into FRangeLayout::Targets. */
	int32 Target = 2;
	/** 0 front, 1 middle, 2 back. */
	int32 Pin = 1;

	int32 Yards() const;
	/** Metres downrange and to the right of the tee. */
	FVector2D PinM() const;
	/** Direction from the tee to the pin, right positive. */
	double AimDeg() const;
};

/** What a shot did in the game. */
struct FGolfOutcome
{
	double AimDeg = 0.0;
	/** 0 when the shot was not hit to a flag. */
	int32 TargetYards = 0;
	double MissM = 0.0;
	bool bHoled = false;
};

namespace GolfGame
{
	/** Turns a shot that flew along the target line to an aim. Distances and offsets stay relative to the aim. */
	void Turn(FGolfShotResult& Shot, double AimDeg);
	/** Distance from the ball at rest to the pin. A slow ball that crosses the hole drops and stops there. */
	void Settle(FGolfShotResult& Shot, const FVector2D& PinM, FGolfOutcome& Outcome);
	/** For example "12 ft 4 in". */
	FString FeetInches(double Metres);
}
