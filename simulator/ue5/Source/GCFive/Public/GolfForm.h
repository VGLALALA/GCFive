#pragma once

#include "CoreMinimal.h"
#include "GolfTrajectory.h"

/** Shot and conditions in the units the panel shows. Right is positive. */
struct FGolfForm
{
	FString Label = TEXT("Driver");
	/** Short name for the club badge. */
	FString Code = TEXT("Dr");
	double BallSpeedMph = 167.0;
	double LaunchDeg = 10.9;
	double DirectionDeg = 0.0;
	double TotalSpinRpm = 2686.0;
	double SpinAxisDeg = 0.0;
	/** Irons and wedges hit down more; used only to estimate the club. */
	bool bIron = false;
	double TemperatureC = 25.0;
	double HumidityPct = 50.0;
	double AltitudeM = 0.0;
	double WindMps = 0.0;
	/** 0 headwind, 90 from the right, 180 tailwind. */
	double WindFromDeg = 0.0;
	double Firmness = 0.5;
	double Moisture = 0.0;
	/** Stimpmeter reading, for example 10 ft 6 in. */
	double GreenFeet = 10.0;
	double GreenInches = 0.0;

	FGolfShotInput ToInput() const;
	double BackspinRpm() const;
	double SidespinRpm() const;
	/** Takes the club and launch from another form and keeps the conditions. */
	void TakeLaunch(const FGolfForm& From);

	/** Tour averages from rust/trajectory/example_input/pga_bag.json, plus one slice. */
	static const TArray<FGolfForm>& Presets();
	/** Name of the shot shape for a curve in metres. */
	static FString Shape(double CurveM);
};
