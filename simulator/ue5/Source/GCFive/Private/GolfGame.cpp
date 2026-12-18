#include "GolfGame.h"

#include "RangeLayout.h"

int32 FGolfGame::Yards() const
{
	return FRangeLayout::Get().Targets[Target].Yards;
}

FVector2D FGolfGame::PinM() const
{
	const FRangeEllipse& G = FRangeLayout::Get().Targets[Target].Green;
	return FVector2D(G.D + (Pin - 1) * 0.5f * G.HalfD, G.R);
}

double FGolfGame::AimDeg() const
{
	const FVector2D P = PinM();
	return FMath::RadiansToDegrees(FMath::Atan2(P.Y, P.X));
}

void GolfGame::Turn(FGolfShotResult& Shot, double AimDeg)
{
	const FQuat Q(FVector::UpVector, FMath::DegreesToRadians(AimDeg));
	for (FGolfPathPoint& P : Shot.Path)
	{
		P.Position = Q.RotateVector(P.Position);
		P.Spin = Q.RotateVector(P.Spin);
	}
}

void GolfGame::Settle(FGolfShotResult& Shot, const FVector2D& PinM, FGolfOutcome& Outcome)
{
	// Half of a 4.25 inch hole. A ball much faster than this rolls over it.
	constexpr double HoleM = 0.054, DropMps = 1.6, OnGroundCm = 1.0;
	const FVector2D Pin = PinM * 100.0;
	Outcome.bHoled = false;
	for (int32 i = 0; i < Shot.Path.Num(); ++i)
	{
		const FGolfPathPoint& P = Shot.Path[i];
		if (P.Time > Shot.HangTimeS && P.SpeedMps < DropMps && P.Position.Z < OnGroundCm && FVector2D::Distance(FVector2D(P.Position), Pin) < HoleM * 100.0)
		{
			Shot.Path.SetNum(i + 1);
			Shot.Path.Last().SpeedMps = 0.0;
			Shot.Path.Last().Spin = FVector::ZeroVector;
			Shot.RestTimeS = Shot.Path.Last().Time;
			Shot.bStillRolling = false;
			Outcome.bHoled = true;
			Outcome.MissM = 0.0;
			return;
		}
	}
	Outcome.MissM = Shot.Path.IsEmpty() ? PinM.Size() : FVector2D::Distance(FVector2D(Shot.Path.Last().Position), Pin) / 100.0;
}

FString GolfGame::FeetInches(double Metres)
{
	const int32 Inches = FMath::RoundToInt32(Metres / 0.0254);
	return Inches < 12 ? FString::Printf(TEXT("%d in"), Inches) : FString::Printf(TEXT("%d ft %d in"), Inches / 12, Inches % 12);
}
