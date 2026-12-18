#include "GolfMetrics.h"

namespace
{
	constexpr double Yd = 1.0 / 0.9144, Ft = 1.0 / 0.3048, Mph = 1.0 / 0.44704;
	using F = const FGolfForm&;
	using R = const FGolfShotResult&;
}

FString GolfMetrics::Number(double Value, int32 Digits)
{
	const double Scale = FMath::Pow(10.0, Digits);
	const double Rounded = FMath::RoundToDouble(Value * Scale) / Scale;
	if (Digits == 0 && FMath::Abs(Rounded) >= 1000.0)
	{
		return FString::FormatAsNumber(static_cast<int32>(Rounded));
	}
	// No "-0.0".
	return FString::Printf(TEXT("%.*f"), Digits, Rounded == 0.0 ? 0.0 : Rounded);
}

FString FGolfMetric::Show(double Value) const
{
	if (!bSided)
	{
		return GolfMetrics::Number(Value, Digits);
	}
	// As on a launch monitor: angles are signed with right positive, distances carry the side.
	if (FCString::Strcmp(Unit, TEXT("deg")) == 0)
	{
		return GolfMetrics::Number(Value, Digits);
	}
	const FString Size = GolfMetrics::Number(FMath::Abs(Value), Digits);
	return FCString::Atod(*Size.Replace(TEXT(","), TEXT(""))) == 0.0 ? Size : Size + (Value > 0.0 ? TEXT(" R") : TEXT(" L"));
}

const TArray<FGolfMetric>& GolfMetrics::All()
{
	using E = EGolfStage;
	static const TArray<FGolfMetric> List = {
		{TEXT("ball_speed"), TEXT("Launch"), TEXT("Ball Speed"), TEXT("mph"), 1, false, E::Launch, [](F A, R) { return A.BallSpeedMph; }},
		{TEXT("launch"), TEXT("Launch"), TEXT("Launch Ang."), TEXT("deg"), 1, false, E::Launch, [](F A, R) { return A.LaunchDeg; }},
		{TEXT("direction"), TEXT("Launch"), TEXT("Launch Dir."), TEXT("deg"), 1, true, E::Launch, [](F A, R) { return A.DirectionDeg; }},
		{TEXT("spin"), TEXT("Launch"), TEXT("Spin Rate"), TEXT("rpm"), 0, false, E::Launch, [](F A, R) { return A.TotalSpinRpm; }},
		{TEXT("backspin"), TEXT("Launch"), TEXT("Backspin"), TEXT("rpm"), 0, false, E::Launch, [](F A, R) { return A.BackspinRpm(); }},
		{TEXT("sidespin"), TEXT("Launch"), TEXT("Sidespin"), TEXT("rpm"), 0, true, E::Launch, [](F A, R) { return A.SidespinRpm(); }},
		{TEXT("axis"), TEXT("Launch"), TEXT("Spin Axis"), TEXT("deg"), 1, true, E::Launch, [](F A, R) { return A.SpinAxisDeg; }},

		{TEXT("carry"), TEXT("Flight"), TEXT("Carry"), TEXT("yd"), 1, false, E::Landing, [](F, R B) { return B.CarryM * Yd; }},
		{TEXT("carry_ahead"), TEXT("Flight"), TEXT("Carry Fwd"), TEXT("yd"), 1, false, E::Landing, [](F, R B) { return B.CarryDownrangeM * Yd; }},
		{TEXT("carry_side"), TEXT("Flight"), TEXT("Side"), TEXT("yd"), 1, true, E::Landing, [](F, R B) { return B.CarryLateralM * Yd; }},
		{TEXT("curve"), TEXT("Flight"), TEXT("Curve"), TEXT("yd"), 1, true, E::Landing, [](F, R B) { return B.CurveM * Yd; }},
		{TEXT("apex"), TEXT("Flight"), TEXT("Height"), TEXT("ft"), 0, false, E::Apex, [](F, R B) { return B.ApexM * Ft; }},
		{TEXT("apex_time"), TEXT("Flight"), TEXT("Apex Time"), TEXT("s"), 2, false, E::Apex, [](F, R B) { return B.ApexTimeS; }},
		{TEXT("apex_ahead"), TEXT("Flight"), TEXT("Apex Dist."), TEXT("yd"), 1, false, E::Apex, [](F, R B) { return B.ApexDownrangeM * Yd; }},
		{TEXT("hang"), TEXT("Flight"), TEXT("Hang Time"), TEXT("s"), 2, false, E::Landing, [](F, R B) { return B.HangTimeS; }},

		{TEXT("land_angle"), TEXT("Landing"), TEXT("Landing Ang."), TEXT("deg"), 1, false, E::Landing, [](F, R B) { return B.LandingAngleDeg; }},
		{TEXT("land_speed"), TEXT("Landing"), TEXT("Landing Spd."), TEXT("mph"), 1, false, E::Landing, [](F, R B) { return B.LandingSpeedMps * Mph; }},
		{TEXT("land_spin"), TEXT("Landing"), TEXT("Landing Spin"), TEXT("rpm"), 0, false, E::Landing, [](F, R B) { return B.LandingSpinRpm; }},
		{TEXT("total"), TEXT("Landing"), TEXT("Total"), TEXT("yd"), 1, false, E::Rest, [](F, R B) { return B.TotalM * Yd; }},
		{TEXT("total_ahead"), TEXT("Landing"), TEXT("Total Fwd"), TEXT("yd"), 1, false, E::Rest, [](F, R B) { return B.TotalDownrangeM * Yd; }},
		{TEXT("total_side"), TEXT("Landing"), TEXT("Side Total"), TEXT("yd"), 1, true, E::Rest, [](F, R B) { return B.TotalLateralM * Yd; }},
		{TEXT("roll"), TEXT("Landing"), TEXT("Roll"), TEXT("yd"), 1, false, E::Rest, [](F, R B) { return B.RollM * Yd; }},
		{TEXT("total_min"), TEXT("Landing"), TEXT("Total Min"), TEXT("yd"), 1, false, E::Rest, [](F, R B) { return B.TotalMinM * Yd; }},
		{TEXT("total_max"), TEXT("Landing"), TEXT("Total Max"), TEXT("yd"), 1, false, E::Rest, [](F, R B) { return B.TotalMaxM * Yd; }},
		{TEXT("bounces"), TEXT("Landing"), TEXT("Bounces"), TEXT(""), 0, false, E::Rest, [](F, R B) { return double(B.Bounces); }},
		{TEXT("rest_time"), TEXT("Landing"), TEXT("Stop Time"), TEXT("s"), 2, false, E::Rest, [](F, R B) { return B.RestTimeS; }},

		{TEXT("density"), TEXT("Air"), TEXT("Air Density"), TEXT("kg/m³"), 3, false, E::Launch, [](F, R B) { return B.AirDensity; }},
		{TEXT("pressure"), TEXT("Air"), TEXT("Pressure"), TEXT("hPa"), 1, false, E::Launch, [](F, R B) { return B.AirPressurePa / 100.0; }},
		{TEXT("viscosity"), TEXT("Air"), TEXT("Viscosity"), TEXT("µPa·s"), 2, false, E::Launch, [](F, R B) { return B.AirViscosity * 1e6; }},

		{TEXT("face"), TEXT("Club Est."), TEXT("Face Ang. Est."), TEXT("deg"), 1, true, E::Launch, [](F A, R) { return EstimateClub(A).FaceDeg; }},
		{TEXT("path"), TEXT("Club Est."), TEXT("Club Path Est."), TEXT("deg"), 1, true, E::Launch, [](F A, R) { return EstimateClub(A).PathDeg; }},
		{TEXT("face_to_path"), TEXT("Club Est."), TEXT("Face/Path Est."), TEXT("deg"), 1, true, E::Launch, [](F A, R) { return EstimateClub(A).FaceToPathDeg; }}};
	return List;
}

const FGolfMetric* GolfMetrics::Find(const FString& Id)
{
	return All().FindByPredicate([&Id](const FGolfMetric& M) { return Id == M.Id; });
}

TArray<FString> GolfMetrics::Defaults()
{
	return {TEXT("carry"), TEXT("total"), TEXT("ball_speed"), TEXT("launch"), TEXT("spin"), TEXT("axis"), TEXT("apex"), TEXT("total_side")};
}

FGolfClubEstimate GolfMetrics::EstimateClub(const FGolfForm& Form)
{
	// The ball starts mostly where the face points, less so with more loft. The spin axis tilts by
	// the face to path angle against the spin loft. The attack angle is an assumed typical value,
	// because the ball alone does not give it. Off-centre hits are not covered.
	const double Share = Form.bIron ? 0.75 : 0.85;
	const double AttackDeg = Form.bIron ? -4.0 : -1.0;
	const double SpinLoftDeg = FMath::Max((Form.LaunchDeg - AttackDeg) / Share, 1.0);
	FGolfClubEstimate E;
	E.FaceToPathDeg = FMath::Tan(FMath::DegreesToRadians(Form.SpinAxisDeg)) * SpinLoftDeg;
	E.FaceDeg = Form.DirectionDeg + (1.0 - Share) * E.FaceToPathDeg;
	E.PathDeg = E.FaceDeg - E.FaceToPathDeg;
	return E;
}

FGolfSpread GolfMetrics::Spread(const TArray<double>& Values)
{
	FGolfSpread S;
	S.Count = Values.Num();
	for (const double V : Values)
	{
		S.Mean += V / S.Count;
	}
	if (S.Count > 1)
	{
		double Sum = 0.0;
		for (const double V : Values)
		{
			Sum += FMath::Square(V - S.Mean);
		}
		S.Deviation = FMath::Sqrt(Sum / (S.Count - 1));
	}
	return S;
}
