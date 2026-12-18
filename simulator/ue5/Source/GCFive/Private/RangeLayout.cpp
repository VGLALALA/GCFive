#include "RangeLayout.h"

namespace
{
	constexpr float FlatHalfWidth = 72.0f;
	constexpr float FlatEnd = 335.0f;
}

float FRangeEllipse::Inside(float InD, float InR) const
{
	const float U = (InD - D) / HalfD;
	const float V = (InR - R) / HalfR;
	const float A = FMath::Atan2(V, U);
	const float Wave = 1.0f + 0.07f * FMath::Sin(2.0f * A + Phase) + 0.05f * FMath::Sin(3.0f * A + 2.3f * Phase);
	return (Wave - FMath::Sqrt(U * U + V * V)) * FMath::Min(HalfD, HalfR);
}

const FRangeLayout& FRangeLayout::Get()
{
	static const FRangeLayout Layout;
	return Layout;
}

FRangeLayout::FRangeLayout()
{
	struct FGreen { int32 Yards; float R, HalfD, HalfR; };
	const FGreen Greens[] = {
		{50, -9, 6, 7}, {100, 13, 8, 9}, {150, -15, 9, 11}, {200, 12, 10, 12}, {250, -10, 11, 13}, {300, 8, 12, 15}};
	for (int32 i = 0; i < UE_ARRAY_COUNT(Greens); ++i)
	{
		const FGreen& G = Greens[i];
		Targets.Add({G.Yards, {G.Yards * 0.9144f, G.R, G.HalfD, G.HalfR, i * 1.7f}});
	}
	struct FSand { int32 Target; float Forward, Right, HalfD, HalfR; };
	const FSand Sand[] = {
		{1, -9.5f, 9, 2.6f, 4.2f}, {1, 3, -13, 4, 2.4f}, {2, -11.5f, -6, 2.8f, 5}, {2, 1, 15, 4.6f, 2.8f},
		{3, -12.5f, 7, 3, 5.5f}, {3, 4, -16.5f, 5, 3}, {4, -13.5f, -9, 3.2f, 5.5f}, {5, -15, 12, 3.4f, 6}};
	for (int32 i = 0; i < UE_ARRAY_COUNT(Sand); ++i)
	{
		const FSand& S = Sand[i];
		const FRangeEllipse& G = Targets[S.Target].Green;
		Bunkers.Add({G.D + S.Forward, G.R + S.Right, S.HalfD, S.HalfR, 0.6f + i * 2.1f});
	}
}

FRangeZones FRangeLayout::Zones(float D, float R) const
{
	FRangeZones Z{-99.0f, -99.0f, 0.0f, 0.0f};
	for (const FRangeTarget& T : Targets)
	{
		Z.Green = FMath::Max(Z.Green, T.Green.Inside(D, R));
	}
	for (const FRangeEllipse& B : Bunkers)
	{
		Z.Sand = FMath::Max(Z.Sand, B.Inside(D, R));
	}
	const float Half = 44.0f + 4.0f * FMath::Sin(D * 0.031f) + 2.5f * FMath::Sin(D * 0.071f + 1.0f);
	Z.Fairway = FMath::Min3(Half - FMath::Abs(R), 322.0f - D, D - 5.0f);
	// The tee line is mown like the fairway in the picture; nothing lands there.
	Z.Wild = FMath::Max3(FMath::Abs(R) - 64.0f, D - 331.0f, -14.0f - D);
	// A wandering edge, not a ruled one.
	Z.Wild -= (Fbm(D * 0.03f + 7.0f, R * 0.03f, 2) - 0.5f) * 20.0f;
	return Z;
}

int32 FRangeLayout::SurfaceAt(float D, float R) const
{
	const FRangeZones Z = Zones(D, R);
	return Z.Sand > 0 ? 5 : Z.Green > 0 ? 0 : Z.Fairway > 0 ? 1 : 3;
}

float FRangeLayout::Noise(float X, float Y)
{
	const auto Hash = [](int32 IX, int32 IY)
	{
		uint32 H = (uint32(IX) * 0x9E3779B1u) ^ (uint32(IY) * 0x85EBCA77u);
		H = (H ^ (H >> 15)) * 0xC2B2AE3Du;
		H = (H ^ (H >> 13)) * 0x27D4EB2Fu;
		return float((H ^ (H >> 16)) & 0xFFFFFFu) / 16777215.0f;
	};
	const float X0 = FMath::FloorToFloat(X), Y0 = FMath::FloorToFloat(Y);
	const float U = FMath::SmoothStep(0.0f, 1.0f, X - X0), V = FMath::SmoothStep(0.0f, 1.0f, Y - Y0);
	const int32 I = int32(X0), J = int32(Y0);
	return FMath::Lerp(FMath::Lerp(Hash(I, J), Hash(I + 1, J), U), FMath::Lerp(Hash(I, J + 1), Hash(I + 1, J + 1), U), V);
}

float FRangeLayout::Fbm(float X, float Y, int32 Octaves)
{
	float Sum = 0, Amp = 1, F = 1, Total = 0;
	for (int32 k = 0; k < Octaves; ++k)
	{
		Sum += Amp * Noise(X * F + k * 17.3f, Y * F - k * 9.1f);
		Total += Amp;
		Amp *= 0.5f;
		F *= 2.03f;
	}
	return Sum / Total;
}

float FRangeLayout::Hills(float D, float R)
{
	const float Side = FMath::Max(FMath::Abs(R) - FlatHalfWidth, 0.0f);
	const float Ahead = FMath::Max(D - FlatEnd, 0.0f);
	const float Behind = FMath::Max(-30.0f - D, 0.0f);
	const float Away = FMath::Sqrt(Side * Side + Ahead * Ahead + Behind * Behind);
	if (Away <= 0.0f)
	{
		return 0.0f;
	}
	const float Near = 1.0f - FMath::Exp(-Away / 45.0f);
	const float Far = FMath::Clamp((Away - 120.0f) / 900.0f, 0.0f, 1.0f);
	const float Banks = Near * (1.5f + 7.0f * Fbm(D * 0.011f + 3.0f, R * 0.011f, 4));
	const float Rise = Far * Far * (3.0f - 2.0f * Far) * 260.0f * FMath::Square(Fbm(D * 0.0011f, R * 0.0011f + 5.0f, 6));
	return Banks + Rise * (Behind > 0.0f ? 0.35f : 1.0f);
}

float FRangeLayout::Height(float D, float R) const
{
	const FRangeZones Z = Zones(D, R);
	const float Bowl = -0.34f * FMath::SmoothStep(0.0f, 0.9f, Z.Sand);
	const float Lip = 0.10f * FMath::SmoothStep(-1.6f, -0.05f, Z.Sand) * (1.0f - FMath::SmoothStep(0.0f, 0.25f, Z.Sand));
	const float Raised = 0.14f * FMath::SmoothStep(-3.0f, 1.0f, Z.Green);
	return Hills(D, R) + FMath::Lerp(Raised + Lip, Bowl, FMath::SmoothStep(0.0f, 0.3f, Z.Sand));
}
