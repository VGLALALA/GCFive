#include "GolfTrajectory.h"

#include "Dom/JsonObject.h"
#include "GolfForm.h"
#include "GolfGame.h"
#include "GolfMetrics.h"
#include "Misc/AutomationTest.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"
#include "RangeLayout.h"
#include "Serialization/JsonReader.h"
#include "Serialization/JsonSerializer.h"

#if WITH_DEV_AUTOMATION_TESTS

namespace
{
	TSharedPtr<FJsonObject> ReadJson(const FString& Name)
	{
		FString Text;
		TSharedPtr<FJsonObject> Object;
		if (FFileHelper::LoadFileToString(Text, *(FPaths::ProjectDir() / TEXT("Tests") / Name)))
		{
			FJsonSerializer::Deserialize(TJsonReaderFactory<>::Create(Text), Object);
		}
		return Object;
	}
}

constexpr EAutomationTestFlags TestFlags = EAutomationTestFlags::EditorContext | EAutomationTestFlags::ClientContext | EAutomationTestFlags::ProductFilter;

// Tests/metrics_N.json and waypoints_N.csv come from the Rust command line program golf-traj.
IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGolfMatchesRust, "GCFive.Trajectory.MatchesRust", TestFlags)
bool FGolfMatchesRust::RunTest(const FString&)
{
	const TSharedPtr<FJsonObject> Inputs = ReadJson(TEXT("reference_input.json"));
	if (!TestTrue(TEXT("reference input read"), Inputs.IsValid()))
	{
		return false;
	}
	const TArray<TSharedPtr<FJsonValue>>& Shots = Inputs->GetArrayField(TEXT("shots"));
	TestEqual(TEXT("shot count"), Shots.Num(), 4);
	const TMap<FString, int32> Surfaces = {{TEXT("green"), 0}, {TEXT("fairway"), 1}, {TEXT("rough"), 4}};
	for (int32 i = 0; i < Shots.Num(); ++i)
	{
		const TSharedPtr<FJsonObject> S = Shots[i]->AsObject();
		const FString Name = S->GetStringField(TEXT("label"));
		FGolfShotInput In;
		In.BallSpeedMps = S->GetNumberField(TEXT("ball_speed"));
		In.LaunchAngleDeg = S->GetNumberField(TEXT("vla"));
		In.DirectionDeg = S->GetNumberField(TEXT("hla"));
		In.TotalSpinRpm = S->GetNumberField(TEXT("total_spin"));
		In.SpinAxisDeg = S->GetNumberField(TEXT("spin_axis"));
		In.TemperatureC = S->GetNumberField(TEXT("temperature"));
		In.Humidity = S->GetNumberField(TEXT("humidity_pct")) / 100.0;
		In.AltitudeM = S->GetNumberField(TEXT("altitude"));
		In.WindMps = S->GetNumberField(TEXT("wind_speed"));
		In.WindFromDeg = S->GetNumberField(TEXT("wind_from_deg"));
		In.Firmness = S->GetNumberField(TEXT("firmness"));
		In.Moisture = S->GetNumberField(TEXT("moisture"));
		In.Surface = Surfaces.FindChecked(S->GetStringField(TEXT("surface")));
		In.PointStepS = 0.01;
		S->TryGetNumberField(TEXT("stimp_ft"), In.StimpFt);

		FGolfShotResult R;
		FString Error;
		if (!TestTrue(Name + TEXT(" simulates"), GolfTrajectory::Simulate(In, R, Error)))
		{
			AddError(Error);
			continue;
		}
		const TSharedPtr<FJsonObject> M = ReadJson(FString::Printf(TEXT("metrics_%d.json"), i + 1));
		if (!TestTrue(TEXT("reference metrics read"), M.IsValid()))
		{
			return false;
		}
		// Tolerance is the rounding of the reference file.
		const auto Check = [&](const TCHAR* Key, double Value, double Tolerance)
		{
			TestEqual(FString::Printf(TEXT("%s %s"), *Name, Key), Value, M->GetNumberField(Key), Tolerance);
		};
		Check(TEXT("carry_m"), R.CarryM, 0.0051);
		Check(TEXT("total_m"), R.TotalM, 0.0051);
		Check(TEXT("carry_lateral_right_m"), R.CarryLateralM, 0.0051);
		Check(TEXT("total_lateral_right_m"), R.TotalLateralM, 0.0051);
		Check(TEXT("curve_right_m"), R.CurveM, 0.0051);
		Check(TEXT("apex_m"), R.ApexM, 0.0051);
		Check(TEXT("hang_time_s"), R.HangTimeS, 0.00051);
		Check(TEXT("landing_angle_deg"), R.LandingAngleDeg, 0.051);
		Check(TEXT("landing_speed_ms"), R.LandingSpeedMps, 0.0051);
		Check(TEXT("landing_spin_rpm"), R.LandingSpinRpm, 0.51);
		Check(TEXT("rest_time_s"), R.RestTimeS, 0.00051);
		Check(TEXT("bounce_count"), R.Bounces, 0.1);
		Check(TEXT("carry_downrange_m"), R.CarryDownrangeM, 0.0051);
		Check(TEXT("total_downrange_m"), R.TotalDownrangeM, 0.0051);
		Check(TEXT("roll_m"), R.RollM, 0.0051);
		Check(TEXT("total_min_m"), R.TotalMinM, 0.0051);
		Check(TEXT("total_max_m"), R.TotalMaxM, 0.0051);
		Check(TEXT("apex_time_s"), R.ApexTimeS, 0.00051);
		Check(TEXT("air_density_kg_m3"), R.AirDensity, 0.000051);
		Check(TEXT("station_pressure_hpa"), R.AirPressurePa / 100.0, 0.0051);
		TestEqual(Name + TEXT(" warning count"), FMath::CountBits(R.Warnings), M->GetArrayField(TEXT("flags")).Num());
		TestEqual(Name + TEXT(" speed at the start"), R.Path[0].SpeedMps, In.BallSpeedMps, 1e-9);

		TArray<FString> Lines;
		FFileHelper::LoadFileToStringArray(Lines, *(FPaths::ProjectDir() / FString::Printf(TEXT("Tests/waypoints_%d.csv"), i + 1)));
		Lines.RemoveAll([](const FString& L) { return L.IsEmpty(); });
		if (!TestEqual(Name + TEXT(" point count"), R.Path.Num(), Lines.Num() - 1))
		{
			continue;
		}
		double Worst = 0.0;
		for (int32 p = 0; p < R.Path.Num(); ++p)
		{
			TArray<FString> Cells;
			Lines[p + 1].ParseIntoArray(Cells, TEXT(","), false);
			const FVector Expected(FCString::Atod(*Cells[1]), FCString::Atod(*Cells[2]), FCString::Atod(*Cells[3]));
			Worst = FMath::Max(Worst, (R.Path[p].Position / 100.0 - Expected).GetAbsMax());
		}
		AddInfo(FString::Printf(TEXT("%s: %d points, largest difference %.6f m"), *Name, R.Path.Num(), Worst));
		TestTrue(Name + TEXT(" path matches"), R.Path.Num() > 100 && Worst < 0.0000501);
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGolfAxes, "GCFive.Trajectory.AxesAndErrors", TestFlags)
bool FGolfAxes::RunTest(const FString&)
{
	FGolfShotInput In;
	In.SpinAxisDeg = 15.0;
	FGolfShotResult R;
	FString Error;
	if (!TestTrue(TEXT("simulates"), GolfTrajectory::Simulate(In, R, Error)))
	{
		return false;
	}
	TestTrue(TEXT("right tilt curves right (+Y)"), R.CarryLateralM > 1.0 && R.Path.Last().Position.Y > 100.0);

	In.SpinAxisDeg = 0.0;
	GolfTrajectory::Simulate(In, R, Error);
	// Backspin: the top of the ball moves back towards the golfer.
	const FVector Top = FQuat::MakeFromRotationVector(R.Path[0].Spin * 0.001).RotateVector(FVector::UpVector);
	TestTrue(TEXT("backspin turns the top backwards"), Top.X < -0.1);

	In.BallSpeedMps = 500.0;
	TestFalse(TEXT("impossible speed is refused"), GolfTrajectory::Simulate(In, R, Error));
	TestTrue(TEXT("refusal says why"), Error.Contains(TEXT("ball_speed")));
	TestTrue(TEXT("refusal leaves no path"), R.Path.IsEmpty());
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGolfFormTest, "GCFive.Panel.Form", TestFlags)
bool FGolfFormTest::RunTest(const FString&)
{
	FGolfForm F;
	F.BallSpeedMph = 100.0;
	F.TotalSpinRpm = 3000.0;
	F.SpinAxisDeg = 30.0;
	F.HumidityPct = 40.0;
	const FGolfShotInput In = F.ToInput();
	TestEqual(TEXT("mph to m/s"), In.BallSpeedMps, 44.704, 1e-9);
	TestEqual(TEXT("percent to fraction"), In.Humidity, 0.4, 1e-9);
	TestEqual(TEXT("backspin"), F.BackspinRpm(), 2598.076, 0.001);
	TestEqual(TEXT("sidespin"), F.SidespinRpm(), 1500.0, 0.001);
	TestEqual(TEXT("curve to the right"), FGolfForm::Shape(20.0), FString(TEXT("Curves right")));
	TestEqual(TEXT("curve to the left"), FGolfForm::Shape(-20.0), FString(TEXT("Curves left")));
	TestEqual(TEXT("straight"), FGolfForm::Shape(1.0), FString(TEXT("Straight")));

	FGolfForm Windy;
	Windy.WindMps = 5.0;
	for (const FGolfForm& P : FGolfForm::Presets())
	{
		Windy.TakeLaunch(P);
		FGolfShotResult R;
		FString Error;
		TestTrue(P.Label + TEXT(" flies"), GolfTrajectory::Simulate(Windy.ToInput(), R, Error));
	}
	TestEqual(TEXT("a club keeps the weather"), Windy.WindMps, 5.0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGolfMetricsTest, "GCFive.Panel.Metrics", TestFlags)
bool FGolfMetricsTest::RunTest(const FString&)
{
	TSet<FString> Ids;
	for (const FGolfMetric& M : GolfMetrics::All())
	{
		Ids.Add(M.Id);
	}
	TestEqual(TEXT("no two metrics share a name"), Ids.Num(), GolfMetrics::All().Num());
	for (const FString& Id : GolfMetrics::Defaults())
	{
		TestNotNull(*Id, GolfMetrics::Find(Id));
	}
	const FGolfMetric* Side = GolfMetrics::Find(TEXT("total_side"));
	TestEqual(TEXT("right"), Side->Show(27.24), FString(TEXT("27.2 R")));
	TestEqual(TEXT("left"), Side->Show(-3.0), FString(TEXT("3.0 L")));
	TestEqual(TEXT("centre has no side"), Side->Show(-0.04), FString(TEXT("0.0")));
	TestEqual(TEXT("angles are signed"), GolfMetrics::Find(TEXT("direction"))->Show(-3.0), FString(TEXT("-3.0")));
	TestEqual(TEXT("thousands"), GolfMetrics::Number(3172.4, 0), FString(TEXT("3,172")));

	const FGolfSpread S = GolfMetrics::Spread({1.0, 2.0, 3.0});
	TestEqual(TEXT("mean"), S.Mean, 2.0, 1e-12);
	TestEqual(TEXT("sample deviation"), S.Deviation, 1.0, 1e-12);
	TestEqual(TEXT("one shot has no spread"), GolfMetrics::Spread({5.0}).Deviation, 0.0);

	FGolfForm F;
	FGolfClubEstimate C = GolfMetrics::EstimateClub(F);
	TestTrue(TEXT("a straight ball means a square club"), C.FaceDeg == 0.0 && C.PathDeg == 0.0);
	F.DirectionDeg = -3.0;
	F.SpinAxisDeg = 16.0;
	F.LaunchDeg = 12.0;
	C = GolfMetrics::EstimateClub(F);
	TestTrue(TEXT("a slice has the face open to a path from outside"), C.FaceToPathDeg > 2.0 && C.PathDeg < C.FaceDeg && C.PathDeg < 0.0);
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGolfGameTest, "GCFive.Game.Flag", TestFlags)
bool FGolfGameTest::RunTest(const FString&)
{
	TestEqual(TEXT("feet and inches"), GolfGame::FeetInches(3.7592), FString(TEXT("12 ft 4 in")));
	TestEqual(TEXT("inches carry over"), GolfGame::FeetInches(0.3048 * 11.99), FString(TEXT("12 ft 0 in")));

	FGolfForm F;
	F.GreenFeet = 10;
	F.GreenInches = 6;
	TestEqual(TEXT("10 ft 6 in"), F.ToInput().StimpFt, 10.5, 1e-12);

	// A wedge on a green: a faster green rolls further, and the speed means nothing on the fairway.
	FGolfShotInput In;
	In.BallSpeedMps = 45.6;
	In.LaunchAngleDeg = 24.2;
	In.TotalSpinRpm = 5000;
	FString Error;
	const auto Roll = [&](int32 Surface, double Stimp) { In.Surface = Surface; In.StimpFt = Stimp; FGolfShotResult R; GolfTrajectory::Simulate(In, R, Error); return R.RollM; };
	TestTrue(TEXT("faster green, longer roll"), Roll(0, 13.0) > Roll(0, 10.0) + 0.5 && Roll(0, 10.0) > Roll(0, 8.0) + 0.5);
	TestEqual(TEXT("no effect on the fairway"), Roll(1, 13.0), Roll(1, 8.0));
	In.StimpFt = 20.0;
	In.Surface = 0;
	FGolfShotResult R;
	TestFalse(TEXT("impossible green speed is refused"), GolfTrajectory::Simulate(In, R, Error));

	for (int32 Target = 0; Target < FRangeLayout::Get().Targets.Num(); ++Target)
	{
		for (int32 Pin = 0; Pin < 3; ++Pin)
		{
			FGolfGame G;
			G.Target = Target;
			G.Pin = Pin;
			const FVector2D P = G.PinM();
			TestEqual(TEXT("the pin stands on the green"), FRangeLayout::Get().SurfaceAt(P.X, P.Y), 0);
			FGolfShotResult Straight;
			Straight.Path.SetNum(2);
			Straight.Path[1].Position = FVector(P.Size() * 100.0, 0, 0);
			Straight.Path[1].Time = 1.0;
			GolfGame::Turn(Straight, G.AimDeg());
			FGolfOutcome O;
			GolfGame::Settle(Straight, P, O);
			TestTrue(TEXT("a straight shot of the right length is at the pin"), O.MissM < 1e-6);
		}
	}

	// A putt across the hole drops when slow and runs on when fast.
	for (const double Speed : {1.0, 3.0})
	{
		FGolfShotResult Putt;
		for (int32 i = 0; i <= 200; ++i)
		{
			FGolfPathPoint P;
			P.Time = 1.0 + i * 0.005;
			P.Position = FVector(900.0 + i, 0, 0);
			P.SpeedMps = Speed;
			Putt.Path.Add(P);
		}
		Putt.HangTimeS = 0.5;
		FGolfOutcome O;
		GolfGame::Settle(Putt, FVector2D(10.0, 0.0), O);
		TestEqual(TEXT("holed"), O.bHoled, Speed < 2.0);
		TestTrue(TEXT("stops in the hole or past it"), O.bHoled ? O.MissM == 0.0 && Putt.Path.Num() < 150 : FMath::IsNearlyEqual(O.MissM, 1.0, 1e-6));
	}
	return true;
}

IMPLEMENT_SIMPLE_AUTOMATION_TEST(FGolfLayout, "GCFive.Range.Layout", TestFlags)
bool FGolfLayout::RunTest(const FString&)
{
	const FRangeLayout& L = FRangeLayout::Get();
	for (const FRangeTarget& T : L.Targets)
	{
		TestEqual(TEXT("green at its distance"), L.SurfaceAt(T.Yards * 0.9144f, T.Green.R), 0);
	}
	for (const FRangeEllipse& B : L.Bunkers)
	{
		TestEqual(TEXT("bunker is sand"), L.SurfaceAt(B.D, B.R), 5);
		TestTrue(TEXT("bunker is drawn sunken"), L.Height(B.D, B.R) < -0.2f);
	}
	TestEqual(TEXT("fairway"), L.SurfaceAt(120, 0), 1);
	TestEqual(TEXT("light rough"), L.SurfaceAt(120, 65), 3);
	for (const float D : {0.0f, 100.0f, 330.0f})
	{
		for (const float R : {-70.0f, 0.0f, 70.0f})
		{
			TestEqual(TEXT("no hills where balls land"), L.Hills(D, R), 0.0f);
		}
	}
	TestTrue(TEXT("hills beyond"), L.Hills(900, 300) > 5.0f);
	return true;
}

#endif
