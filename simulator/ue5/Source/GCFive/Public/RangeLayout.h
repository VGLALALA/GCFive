#pragma once

#include "CoreMinimal.h"

/** Wavy ellipse on the ground. D is metres downrange of the ball, R metres to the right. */
struct FRangeEllipse
{
	float D, R, HalfD, HalfR, Phase;

	/** Approximate signed distance to the edge, m, positive inside. */
	float Inside(float InD, float InR) const;
};

struct FRangeTarget
{
	int32 Yards;
	FRangeEllipse Green;
};

/** Signed distances in m, positive inside. */
struct FRangeZones
{
	float Green, Sand, Fairway, Wild;
};

/** Same layout as rust/range/src/layout.rs. */
class FRangeLayout
{
public:
	static const FRangeLayout& Get();

	TArray<FRangeTarget> Targets;
	TArray<FRangeEllipse> Bunkers;

	FRangeZones Zones(float D, float R) const;
	/** Surface number as in GolfShot::surface. */
	int32 SurfaceAt(float D, float R) const;

	/** Height of the land that the physics ignores, m. Zero where balls land. */
	static float Hills(float D, float R);
	/** Drawn ground height, m: hills plus sunken bunkers and raised greens. */
	float Height(float D, float R) const;

	static float Noise(float X, float Y);
	static float Fbm(float X, float Y, int32 Octaves);

private:
	FRangeLayout();
};
