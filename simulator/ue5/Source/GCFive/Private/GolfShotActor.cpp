#include "GolfShotActor.h"

#include "Camera/CameraActor.h"
#include "Camera/CameraComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/StaticMesh.h"
#include "Engine/GameViewportClient.h"
#include "Engine/World.h"
#include "EngineUtils.h"
#include "GameFramework/PlayerController.h"
#include "GameFramework/SpectatorPawn.h"
#include "Framework/Application/SlateApplication.h"
#include "GCFive.h"
#include "GolfPanel.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/CommandLine.h"
#include "Misc/Parse.h"
#include "ProceduralMeshComponent.h"
#include "RangeLayout.h"
#include "RangeWorld.h"
#include "UnrealClient.h"

namespace
{
	constexpr double BallRadiusCm = 2.1335;
	constexpr double CmPerM = 100.0;
	const TCHAR* ViewNames[] = {TEXT("tee"), TEXT("follow"), TEXT("side"), TEXT("landing"), TEXT("ball"), TEXT("free")};
	static_assert(UE_ARRAY_COUNT(ViewNames) == static_cast<int32>(EGolfView::Count));

	FVector Flat(const FVector& V)
	{
		return FVector(V.X, V.Y, 0);
	}
}

AGolfShotActor::AGolfShotActor()
{
	PrimaryActorTick.bCanEverTick = true;
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
	Ball = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Ball"));
	Ball->SetupAttachment(RootComponent);
	Ball->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Trace = CreateDefaultSubobject<UProceduralMeshComponent>(TEXT("Trace"));
	Trace->SetupAttachment(RootComponent);
	Trace->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Trace->SetCastShadow(false);
}

void AGolfShotActor::BeginPlay()
{
	Super::BeginPlay();
	Ball->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Game/Range/golf_ball.golf_ball")));
	UMaterialInstanceDynamic* Paint = ARangeWorld::Paint(this, FLinearColor::White, 0.22f, TEXT("M_Ball"));
	Paint->SetScalarParameterValue(TEXT("Mark"), 1.0f);
	Ball->SetMaterial(0, Paint);
	TracePaint = ARangeWorld::Paint(this, FLinearColor(1.0f, 0.30f, 0.01f), 1.0f, TEXT("M_Trace"));

	Camera = GetWorld()->SpawnActor<ACameraActor>();
	Camera->GetCameraComponent()->bConstrainAspectRatio = false;

	// free:D:R:up:pitch:yaw@0 looks from any place, in metres and degrees.
	// -GolfShots=tee@0,follow@2.5 writes one picture each into -GolfFolder= and quits.
	FString List;
	int32 Club = 0;
	FParse::Value(FCommandLine::Get(), TEXT("GolfClub="), Club);
	FParse::Value(FCommandLine::Get(), TEXT("GolfFolder="), CaptureFolder);
	if (FParse::Value(FCommandLine::Get(), TEXT("GolfShots="), List, false))
	{
		TArray<FString> Items;
		List.ParseIntoArray(Items, TEXT(","));
		for (const FString& Item : Items)
		{
			FString Name, At;
			if (!Item.Split(TEXT("@"), &Name, &At))
			{
				UE_LOG(LogGCFive, Error, TEXT("Bad picture %s, expected view@seconds"), *Item);
				continue;
			}
			TArray<FString> Place;
			Name.ParseIntoArray(Place, TEXT(":"));
			if (Place.Num() > 1 && (Place[0] == TEXT("click") || Place[0] == TEXT("key")))
			{
				Captures.Add({EGolfView::Tee, FString::Printf(TEXT("act_%02d"), Captures.Num()), 0.0, {}, Name});
				continue;
			}
			if (Place.Num() == 6 && Place[0] == TEXT("free"))
			{
				const auto V = [&Place](int32 i) { return FCString::Atod(*Place[i]); };
				const double Up = V(3) + FRangeLayout::Get().Height(V(1), V(2));
				Captures.Add({EGolfView::Free, FString::Printf(TEXT("free_%d"), Captures.Num()), FCString::Atod(*At),
					FTransform(FRotator(V(4), V(5), 0), FVector(V(1), V(2), Up) * CmPerM), {}});
				continue;
			}
			for (int32 i = 0; i < UE_ARRAY_COUNT(ViewNames); ++i)
			{
				if (Name == ViewNames[i])
				{
					Captures.Add({static_cast<EGolfView>(i), FString::Printf(TEXT("%s_%s"), *Name, *At), FCString::Atod(*At), {}, {}});
				}
			}
		}
	}
	HitPreset(Club);
	SetView(EGolfView::Tee);

	UGameViewportClient* Viewport = GetWorld()->GetGameViewport();
	APlayerController* Player = GetWorld()->GetFirstPlayerController();
	if (Viewport && Player && !FParse::Param(FCommandLine::Get(), TEXT("GolfNoPanel")))
	{
		Panel = SNew(SGolfPanel, this);
		Viewport->AddViewportWidgetContent(Panel.ToSharedRef(), 10);
		Player->SetShowMouseCursor(true);
		Player->SetInputMode(FInputModeGameAndUI().SetHideCursorDuringCapture(true));
		if (FParse::Param(FCommandLine::Get(), TEXT("GolfTable")))
		{
			Panel->ToggleTable();
		}
		if (FParse::Param(FCommandLine::Get(), TEXT("GolfForm")))
		{
			Panel->ToggleForm();
		}
	}
}

void AGolfShotActor::HitPreset(int32 Index)
{
	const TArray<FGolfForm>& Presets = FGolfForm::Presets();
	if (Presets.IsValidIndex(Index))
	{
		Form.TakeLaunch(Presets[Index]);
		HitForm();
	}
}

bool AGolfShotActor::HitForm()
{
	if (!Hit(Form.Label, Form.ToInput()))
	{
		return false;
	}
	Flown = Form;
	ShownNumber = ++LastNumber;
	// Each record holds its whole path, so the oldest ones go.
	constexpr int32 Keep = 60;
	if (Records.Num() >= Keep)
	{
		Records.RemoveAt(0);
	}
	Records.Add({ShownNumber, Flown, LastInput, Shot, Outcome});
	return true;
}

void AGolfShotActor::EndPlay(const EEndPlayReason::Type Reason)
{
	if (Panel && GetWorld()->GetGameViewport())
	{
		GetWorld()->GetGameViewport()->RemoveViewportWidgetContent(Panel.ToSharedRef());
	}
	Panel.Reset();
	Super::EndPlay(Reason);
}

bool AGolfShotActor::Hit(const FString& InLabel, FGolfShotInput Input)
{
	FGolfShotResult Result;
	FGolfOutcome Next;
	if (Game.bOn)
	{
		Next.AimDeg = Game.AimDeg();
		Next.TargetYards = Game.Yards();
		// The wind keeps its direction on the range while the player turns.
		Input.WindFromDeg = FMath::Fmod(Input.WindFromDeg - Next.AimDeg, 360.0);
	}
	Problem.Reset();
	bool bFlew = GolfTrajectory::Simulate(Input, Result, Problem);
	const FVector2D Land = FVector2D(Result.CarryDownrangeM, Result.CarryLateralM).GetRotated(Next.AimDeg);
	const int32 Surface = FRangeLayout::Get().SurfaceAt(Land.X, Land.Y);
	if (bFlew && Surface != Input.Surface)
	{
		Input.Surface = Surface;
		bFlew = GolfTrajectory::Simulate(Input, Result, Problem);
	}
	if (!bFlew)
	{
		UE_LOG(LogGCFive, Warning, TEXT("Shot refused: %s"), *Problem);
		return false;
	}
	GolfGame::Turn(Result, Next.AimDeg);
	if (Game.bOn)
	{
		GolfGame::Settle(Result, Game.PinM(), Next);
	}
	Outcome = Next;
	Adopt(Result, Input);
	UE_LOG(LogGCFive, Display, TEXT("%s: carry %.2f m, total %.2f m, apex %.2f m, %d bounces, surface %d"),
		*InLabel, Shot.CarryM, Shot.TotalM, Shot.ApexM, Shot.Bounces, Surface);
	return true;
}

void AGolfShotActor::Adopt(const FGolfShotResult& Result, const FGolfShotInput& Input)
{
	LastInput = Input;
	Shot = Result;
	Attitude.Reset(Shot.Path.Num());
	FQuat Q = FQuat(FRotator(12, 35, 0));
	for (int32 i = 0; i < Shot.Path.Num(); ++i)
	{
		if (i > 0)
		{
			Q = (FQuat::MakeFromRotationVector(Shot.Path[i - 1].Spin * (Shot.Path[i].Time - Shot.Path[i - 1].Time)) * Q).GetNormalized();
		}
		Attitude.Add(Q);
	}
	Replay();
}

FQuat AGolfShotActor::Aim() const
{
	const double Deg = bWaiting ? (Game.bOn ? Game.AimDeg() : 0.0) : Outcome.AimDeg;
	return FQuat(FVector::UpVector, FMath::DegreesToRadians(Deg));
}

void AGolfShotActor::SetGame(const FGolfGame& New)
{
	Game = New;
	Game.Target = FMath::Clamp(Game.Target, 0, FRangeLayout::Get().Targets.Num() - 1);
	Game.Pin = FMath::Clamp(Game.Pin, 0, 2);
	for (TActorIterator<ARangeWorld> It(GetWorld()); It; ++It)
	{
		for (int32 i = 0; i < FRangeLayout::Get().Targets.Num(); ++i)
		{
			FGolfGame Middle;
			Middle.Target = i;
			It->PlacePin(i, Game.bOn && i == Game.Target ? Game.PinM() : Middle.PinM());
		}
	}
	Time = 0.0;
	bPaused = true;
	bWaiting = true;
	SetView(EGolfView::Tee);
}

TArray<double> AGolfShotActor::GetMisses() const
{
	TArray<double> Out;
	for (const FGolfRecord& R : Records)
	{
		const bool bFlying = R.Number == ShownNumber && R.Number == LastNumber && !bWaiting && Time < R.Shot.RestTimeS - 0.01;
		if (R.Number > CountFrom && R.Outcome.TargetYards == Game.Yards() && !bFlying)
		{
			Out.Add(R.Outcome.MissM);
		}
	}
	return Out;
}

void AGolfShotActor::ShowRecord(int32 Number)
{
	if (const FGolfRecord* Found = Records.FindByPredicate([Number](const FGolfRecord& R) { return R.Number == Number; }))
	{
		ShownNumber = Number;
		Flown = Found->Form;
		Outcome = Found->Outcome;
		Adopt(Found->Shot, Found->Input);
	}
}

void AGolfShotActor::Replay()
{
	Time = 0.0;
	bPaused = false;
	bCut = true;
}

void AGolfShotActor::SetView(EGolfView InView)
{
	APlayerController* Player = GetWorld()->GetFirstPlayerController();
	if (!Player)
	{
		return;
	}
	if (InView == EGolfView::Free)
	{
		if (APawn* Pawn = Player->GetPawn())
		{
			// Start flying from where the last camera stood.
			Pawn->SetActorLocation(Camera->GetActorLocation());
			Player->SetControlRotation(Camera->GetActorRotation());
			Player->SetViewTarget(Pawn);
		}
	}
	else
	{
		Player->SetViewTarget(Camera);
	}
	View = InView;
	bCut = true;
}

FVector AGolfShotActor::Drawn(double At) const
{
	const FVector P = Shot.PositionAt(At);
	const double Ground = FRangeLayout::Get().Height(P.X / CmPerM, P.Y / CmPerM);
	const double Weight = FMath::Clamp(1.0 - P.Z / (2.0 * CmPerM), 0.0, 1.0);
	return P + FVector(0, 0, Ground * Weight * CmPerM + BallRadiusCm);
}

void AGolfShotActor::Keys()
{
	const APlayerController* Player = GetWorld()->GetFirstPlayerController();
	if (!Player)
	{
		return;
	}
	const auto Pressed = [Player](const FKey& K) { return Player->WasInputKeyJustPressed(K); };
	const FKey Digits[] = {EKeys::One, EKeys::Two, EKeys::Three, EKeys::Four, EKeys::Five, EKeys::Six};
	for (int32 i = 0; i < UE_ARRAY_COUNT(Digits); ++i)
	{
		if (Pressed(Digits[i]))
		{
			SetView(static_cast<EGolfView>(i));
		}
	}
	const FKey Clubs[] = {EKeys::F1, EKeys::F2, EKeys::F3, EKeys::F4, EKeys::F5, EKeys::F6, EKeys::F7};
	for (int32 i = 0; i < UE_ARRAY_COUNT(Clubs); ++i)
	{
		if (Pressed(Clubs[i]))
		{
			HitPreset(i);
		}
	}
	if (Pressed(EKeys::SpaceBar) || Pressed(EKeys::R))
	{
		Replay();
	}
	if (Pressed(EKeys::P))
	{
		bPaused = !bPaused;
	}
	if (Pressed(EKeys::Enter))
	{
		HitForm();
	}
	if (Panel)
	{
		if (Pressed(EKeys::Tab))
		{
			Panel->ToggleTable();
		}
		if (Pressed(EKeys::E))
		{
			Panel->ToggleForm();
		}
		if (Pressed(EKeys::G))
		{
			Panel->ToggleGame();
		}
		if (Pressed(EKeys::T))
		{
			Panel->TogglePick();
		}
		if (Pressed(EKeys::H))
		{
			Panel->ToggleHidden();
		}
	}
}

void AGolfShotActor::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	Keys();
	bWaiting = bWaiting && bPaused;
	if (Shot.Path.IsEmpty())
	{
		return;
	}
	if (!Captures.IsEmpty())
	{
		RunCaptures(DeltaSeconds);
	}
	else if (!bPaused)
	{
		Time = FMath::Min(Time + DeltaSeconds * Speed, Shot.Path.Last().Time);
	}

	const FVector P = Drawn(Time);
	int32 i = 0;
	while (i + 1 < Shot.Path.Num() && Shot.Path[i + 1].Time <= Time)
	{
		++i;
	}
	Ball->SetWorldRotation(FQuat::MakeFromRotationVector(Shot.Path[i].Spin * FMath::Max(Time - Shot.Path[i].Time, 0.0)) * Attitude[i]);
	Ball->SetWorldLocation(P);
	AimCamera(DeltaSeconds);

	// A far ball is drawn larger so that it stays visible.
	const APlayerController* Player = GetWorld()->GetFirstPlayerController();
	const FVector Eye = View == EGolfView::Free && Player ? Player->PlayerCameraManager->GetCameraLocation() : Camera->GetActorLocation();
	Ball->SetWorldScale3D(FVector(FMath::Max(1.0, FVector::Dist(Eye, P) * 0.0013 / BallRadiusCm)));
	DrawTrace();
}

void AGolfShotActor::AimCamera(float DeltaSeconds)
{
	if (View == EGolfView::Free)
	{
		return;
	}
	const FVector Rest(0, 0, BallRadiusCm);
	const FVector P = Drawn(Time);
	const FVector Overall = Flat(Shot.Path.Last().Position).GetSafeNormal(UE_SMALL_NUMBER, FVector::ForwardVector);
	const FVector Move = Flat(Shot.PositionAt(Time + 0.05) - Shot.PositionAt(FMath::Max(Time - 0.05, 0.0)));
	// A nearly stopped ball has no useful direction of its own.
	const FVector Heading = (Move.GetSafeNormal() * FMath::Min(Move.Size() / CmPerM, 1.0) + Overall * 0.3).GetSafeNormal(UE_SMALL_NUMBER, Overall);
	const double High = P.Z / CmPerM;

	FVector From, Look;
	float Fov = 50.0f;
	switch (View)
	{
	case EGolfView::Follow:
		From = P - Heading * (5.5 + High * 0.12) * CmPerM + FVector(0, 0, (1.1 + High * 0.03) * CmPerM);
		Look = P + Heading * 6.0 * CmPerM;
		Fov = 72.0f;
		break;
	case EGolfView::Side:
	{
		const double Reach = Shot.TotalM * CmPerM;
		// High enough to look over the trees beside the range.
		From = Aim().RotateVector(FVector(Reach * 0.5, Reach * 0.40 + 2500, 5200));
		Look = Aim().RotateVector(FVector(Reach * 0.5, 0, 900));
		Fov = 98.0f;
		break;
	}
	case EGolfView::Landing:
	{
		const FVector End = Drawn(Shot.HangTimeS);
		From = End + FVector(-2300, 900, 260);
		Look = P;
		Fov = 46.0f;
		break;
	}
	case EGolfView::Ball:
		From = P + FVector(-17, 13, 5.5);
		Look = P;
		Fov = 34.0f;
		break;
	default:
	{
		// Behind the player, panning and zooming after the ball like a camera operator.
		From = Aim().RotateVector(FVector(-390, 42, 155));
		const double Gone = FMath::Clamp(FVector::Dist(P, Rest) / 6000.0, 0.0, 1.0);
		const FVector Ahead = FMath::Lerp(FMath::Lerp(Rest, Aim().RotateVector(FVector(6000, 0, 500)), 0.05), P, Gone) - From;
		Fov = 68.0 - 16.0 * Gone;
		const double Level = Flat(Ahead).Size();
		// Once the ball climbs, keep it in the upper part of the picture and the range below.
		const double Pitch = FMath::Atan2(Ahead.Z, Level) - Gone * 0.14 * FMath::DegreesToRadians(Fov);
		Look = From + FVector(Ahead.X, Ahead.Y, Level * FMath::Tan(Pitch));
		break;
	}
	}
	const double Floor = FRangeLayout::Get().Height(From.X / CmPerM, From.Y / CmPerM) * CmPerM + 4.0;
	From.Z = FMath::Max(From.Z, Floor);
	const FRotator Turn = (Look - From).Rotation();
	UCameraComponent* Lens = Camera->GetCameraComponent();
	if (bCut || View == EGolfView::Ball || View == EGolfView::Follow)
	{
		Camera->SetActorLocationAndRotation(From, Turn);
		Lens->SetFieldOfView(Fov);
		if (bCut)
		{
			if (const APlayerController* Player = GetWorld()->GetFirstPlayerController())
			{
				Player->PlayerCameraManager->SetGameCameraCutThisFrame();
			}
		}
		bCut = false;
		return;
	}
	const float Ease = 1.0f - FMath::Exp(-DeltaSeconds * 9.0f);
	Camera->SetActorLocationAndRotation(
		FMath::Lerp(Camera->GetActorLocation(), From, Ease), FQuat::Slerp(Camera->GetActorQuat(), Turn.Quaternion(), Ease));
	Lens->SetFieldOfView(FMath::Lerp(Lens->FieldOfView, Fov, Ease));
}

void AGolfShotActor::DrawTrace()
{
	// A ribbon that faces the camera, a few pixels wide at any distance.
	const bool bShow = View != EGolfView::Ball && Time > 0.02;
	Trace->SetVisibility(bShow);
	if (!bShow)
	{
		return;
	}
	const APlayerController* Player = GetWorld()->GetFirstPlayerController();
	const FVector Eye = View == EGolfView::Free && Player ? Player->PlayerCameraManager->GetCameraLocation() : Camera->GetActorLocation();
	constexpr double Step = 0.02;
	const double First = View == EGolfView::Follow ? FMath::Max(0.0, Time - 1.2) : 0.0;
	const double Until = FMath::Min(Time, Shot.HangTimeS + (Shot.RestTimeS - Shot.HangTimeS) * 0.98);
	const int32 N = FMath::Max(2, FMath::CeilToInt32((Until - First) / Step) + 1);
	TArray<FVector> Points, V, Normals;
	TArray<FVector2D> UV;
	TArray<int32> T;
	for (int32 i = 0; i < N; ++i)
	{
		Points.Add(Drawn(FMath::Min(First + i * Step, Until)));
	}
	for (int32 i = 0; i < N; ++i)
	{
		const FVector Along = Points[FMath::Min(i + 1, N - 1)] - Points[FMath::Max(i - 1, 0)];
		const FVector ToEye = Eye - Points[i];
		const double Half = FMath::Clamp(ToEye.Size() * 0.0021, 0.6, 60.0);
		const FVector Side = FVector::CrossProduct(Along, ToEye).GetSafeNormal() * Half;
		V.Add(Points[i] - Side);
		V.Add(Points[i] + Side);
		const double U = double(i) / (N - 1);
		UV.Add(FVector2D(U, 0));
		UV.Add(FVector2D(U, 1));
		if (i > 0)
		{
			const int32 A = 2 * i - 2;
			T.Append({A, A + 1, A + 2, A + 1, A + 3, A + 2});
		}
	}
	Trace->CreateMeshSection(0, V, T, Normals, UV, TArray<FColor>(), TArray<FProcMeshTangent>(), false);
	Trace->SetMaterial(0, TracePaint);
}

void AGolfShotActor::Act(const FString& Action) const
{
#if !UE_BUILD_SHIPPING
	TArray<FString> Part;
	Action.ParseIntoArray(Part, TEXT(":"));
	FSlateApplication& App = FSlateApplication::Get();
	if (Part[0] == TEXT("key"))
	{
		const FKeyEvent Key(FKey(*Part[1]), FModifierKeysState(), 0, false, 0, 0);
		App.ProcessKeyDownEvent(Key);
		App.ProcessKeyUpEvent(Key);
	}
	else if (Panel && Part.Num() == 3)
	{
		const FVector2f At = Panel->ToScreen(FVector2f(FCString::Atof(*Part[1]), FCString::Atof(*Part[2])));
		const FPointerEvent Move(0, At, At, TSet<FKey>(), FKey(), 0, FModifierKeysState());
		const FPointerEvent Down(0, At, At, TSet<FKey>({EKeys::LeftMouseButton}), EKeys::LeftMouseButton, 0, FModifierKeysState());
		const FPointerEvent Up(0, At, At, TSet<FKey>(), EKeys::LeftMouseButton, 0, FModifierKeysState());
		App.ProcessMouseMoveEvent(Move);
		App.ProcessMouseButtonDownEvent(nullptr, Down);
		App.ProcessMouseButtonUpEvent(Up);
	}
#endif
}

void AGolfShotActor::RunCaptures(float DeltaSeconds)
{
	const FCapture& C = Captures[0];
	const bool bAct = !C.Action.IsEmpty();
	const int32 Settle = bAct ? 45 : 150;
	constexpr int32 Measure = 60;
	if (bAct)
	{
		if (CaptureFrame == 5)
		{
			Act(C.Action);
		}
		if (!bPaused)
		{
			Time = FMath::Min(Time + DeltaSeconds * Speed, Shot.Path.Last().Time);
		}
		if (CaptureFrame == Settle && Panel)
		{
			UE_LOG(LogGCFive, Display, TEXT("After %s: view %s, table %d, form %d, hidden %d, chosen %s, flown %s, speed %.2f, paused %d, time %.2f of %.2f, pick %d, shot %d of %d, tiles %s, game %d, %d yd pin %d, green %.0f ft %.0f in, miss %s holed %d counted %d waiting %d"),
				*C.Action, ViewNames[static_cast<int32>(View)], Panel->IsTable(), Panel->IsForm(), Panel->GetVisibility() == EVisibility::Collapsed,
				*Form.Label, *Flown.Label, Speed, bPaused, Time, Shot.Path.Last().Time,
				Panel->IsPick(), ShownNumber, Records.Num(), *FString::Join(Panel->GetTiles(), TEXT(" ")),
				Game.bOn, Game.Yards(), Game.Pin, Form.GreenFeet, Form.GreenInches, *GolfGame::FeetInches(Outcome.MissM), Outcome.bHoled, GetMisses().Num(), bWaiting);
		}
	}
	else if (CaptureFrame == 0)
	{
		SetView(C.View);
		APlayerController* Player = GetWorld()->GetFirstPlayerController();
		if (C.Eye && Player && Player->GetPawn())
		{
			Player->GetPawn()->SetActorLocation(C.Eye->GetLocation());
			Player->SetControlRotation(C.Eye->Rotator());
		}
		CaptureSeconds = 0.0;
	}
	if (!bAct)
	{
		Time = FMath::Min(C.Time, Shot.Path.Last().Time);
	}
	if (CaptureFrame >= Settle - Measure && CaptureFrame < Settle)
	{
		CaptureSeconds += FApp::GetDeltaTime();
	}
	if (CaptureFrame == Settle && !bAct)
	{
		UE_LOG(LogGCFive, Display, TEXT("Picture %s: %.1f ms per frame"), *C.Name, CaptureSeconds * 1000.0 / Measure);
		FScreenshotRequest::RequestScreenshot(CaptureFolder / (C.Name + TEXT(".png")), Panel.IsValid(), false);
	}
	if (++CaptureFrame > Settle + 10)
	{
		CaptureFrame = 0;
		Captures.RemoveAt(0);
		if (Captures.IsEmpty())
		{
			FPlatformMisc::RequestExit(false);
		}
	}
}

AGCFiveGameMode::AGCFiveGameMode()
{
	DefaultPawnClass = ASpectatorPawn::StaticClass();
}

void AGCFiveGameMode::BeginPlay()
{
	Super::BeginPlay();
	GetWorld()->SpawnActor<ARangeWorld>();
	GetWorld()->SpawnActor<AGolfShotActor>();
}
