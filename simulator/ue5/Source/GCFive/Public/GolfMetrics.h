#pragma once

#include "CoreMinimal.h"
#include "GolfForm.h"

/** When a number is known while the shot plays. */
enum class EGolfStage : uint8 { Launch, Apex, Landing, Rest };

/** One number the simulator gives for a shot, in panel units. */
struct FGolfMetric
{
	const TCHAR* Id;
	const TCHAR* Group;
	const TCHAR* Name;
	const TCHAR* Unit;
	int32 Digits;
	/** Shown as left or right; positive is right. */
	bool bSided;
	EGolfStage Stage;
	double (*Get)(const FGolfForm&, const FGolfShotResult&);

	FString Show(double Value) const;
};

/** Club delivery worked out from the ball alone. It holds for a hit on the sweet spot only. */
struct FGolfClubEstimate
{
	double FaceDeg = 0.0;
	double PathDeg = 0.0;
	double FaceToPathDeg = 0.0;
};

struct FGolfSpread
{
	int32 Count = 0;
	double Mean = 0.0;
	double Deviation = 0.0;
};

namespace GolfMetrics
{
	const TArray<FGolfMetric>& All();
	const FGolfMetric* Find(const FString& Id);
	/** The eight a new user sees. */
	TArray<FString> Defaults();
	FGolfClubEstimate EstimateClub(const FGolfForm& Form);
	FGolfSpread Spread(const TArray<double>& Values);
	FString Number(double Value, int32 Digits);
}
