#include "GolfForm.h"

FGolfShotInput FGolfForm::ToInput() const
{
	FGolfShotInput In;
	In.BallSpeedMps = BallSpeedMph * 0.44704;
	In.LaunchAngleDeg = LaunchDeg;
	In.DirectionDeg = DirectionDeg;
	In.TotalSpinRpm = TotalSpinRpm;
	In.SpinAxisDeg = SpinAxisDeg;
	In.TemperatureC = TemperatureC;
	In.Humidity = HumidityPct / 100.0;
	In.AltitudeM = AltitudeM;
	In.WindMps = WindMps;
	In.WindFromDeg = WindFromDeg;
	In.Firmness = Firmness;
	In.Moisture = Moisture;
	In.StimpFt = GreenFeet + GreenInches / 12.0;
	return In;
}

double FGolfForm::BackspinRpm() const
{
	return TotalSpinRpm * FMath::Cos(FMath::DegreesToRadians(SpinAxisDeg));
}

double FGolfForm::SidespinRpm() const
{
	return TotalSpinRpm * FMath::Sin(FMath::DegreesToRadians(SpinAxisDeg));
}

void FGolfForm::TakeLaunch(const FGolfForm& From)
{
	Label = From.Label;
	Code = From.Code;
	BallSpeedMph = From.BallSpeedMph;
	LaunchDeg = From.LaunchDeg;
	DirectionDeg = From.DirectionDeg;
	TotalSpinRpm = From.TotalSpinRpm;
	SpinAxisDeg = From.SpinAxisDeg;
	bIron = From.bIron;
}

const TArray<FGolfForm>& FGolfForm::Presets()
{
	static const TArray<FGolfForm> List = []
	{
		struct FRow { const TCHAR* Label; const TCHAR* Code; double Speed, Launch, Direction, Spin, Axis; bool bIron; };
		const FRow Rows[] = {
			{TEXT("Driver"), TEXT("Dr"), 167, 10.9, 0, 2686, 0, false},
			{TEXT("Driver Low Spin"), TEXT("Dr"), 167, 10.9, 0, 1800, 0, false},
			{TEXT("3 Wood"), TEXT("3w"), 158, 9.2, 0, 3655, 0, false},
			{TEXT("5 Iron"), TEXT("5i"), 132, 12.1, 0, 5361, 0, true},
			{TEXT("7 Iron"), TEXT("7i"), 120, 16.3, 0, 7097, 0, true},
			{TEXT("Pitching Wedge"), TEXT("PW"), 102, 24.2, 0, 9304, 0, true},
			{TEXT("Driver Slice"), TEXT("Dr"), 160, 12, -3, 3300, 16, false}};
		TArray<FGolfForm> Out;
		for (const FRow& R : Rows)
		{
			FGolfForm F;
			F.Label = R.Label;
			F.Code = R.Code;
			F.BallSpeedMph = R.Speed;
			F.LaunchDeg = R.Launch;
			F.DirectionDeg = R.Direction;
			F.TotalSpinRpm = R.Spin;
			F.SpinAxisDeg = R.Axis;
			F.bIron = R.bIron;
			Out.Add(F);
		}
		return Out;
	}();
	return List;
}

FString FGolfForm::Shape(double CurveM)
{
	constexpr double StraightM = 3.0;
	return CurveM > StraightM ? TEXT("Curves right") : CurveM < -StraightM ? TEXT("Curves left") : TEXT("Straight");
}
