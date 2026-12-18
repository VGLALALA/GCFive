#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "GameFramework/GameModeBase.h"
#include "GolfForm.h"
#include "GolfGame.h"
#include "GolfTrajectory.h"
#include "GolfShotActor.generated.h"

class ACameraActor;
class SGolfPanel;
class UMaterialInstanceDynamic;
class UProceduralMeshComponent;
class UStaticMeshComponent;

enum class EGolfView : uint8
{
	Tee,
	Follow,
	Side,
	Landing,
	Ball,
	Free,
	Count
};

/** Plays shots from the Rust model: ball, trace and the six cameras. */
/** A shot of this session. */
struct FGolfRecord
{
	int32 Number = 0;
	FGolfForm Form;
	FGolfShotInput Input;
	FGolfShotResult Shot;
	FGolfOutcome Outcome;
};

UCLASS()
class AGolfShotActor : public AActor
{
	GENERATED_BODY()

public:
	AGolfShotActor();
	virtual void Tick(float DeltaSeconds) override;

	/** Simulates and plays a shot. The landing spot decides the surface. */
	bool Hit(const FString& InLabel, FGolfShotInput Input);
	void HitPreset(int32 Index);
	/** Hits what the form says. */
	bool HitForm();
	void SetView(EGolfView InView);
	EGolfView GetView() const { return View; }
	void Replay();
	const FGolfShotResult& GetShot() const { return Shot; }
	const FGolfForm& GetFlown() const { return Flown; }
	int32 GetSurface() const { return LastInput.Surface; }
	/** Oldest first. */
	const TArray<FGolfRecord>& GetRecords() const { return Records; }
	int32 GetShown() const { return ShownNumber; }
	const FGolfOutcome& GetOutcome() const { return Outcome; }
	const FGolfGame& GetGame() const { return Game; }
	/** Sets up the flag and turns the player towards it. */
	void SetGame(const FGolfGame& New);
	/** Distances to the pin of the finished shots at the current green. */
	TArray<double> GetMisses() const;
	void ClearMisses() { CountFrom = LastNumber; }
	/** Standing at the tee for the next shot, before it is hit. */
	bool IsWaiting() const { return bWaiting; }
	/** Plays an earlier shot again. */
	void ShowRecord(int32 Number);
	/** Ball centre as drawn: the flat physics path laid onto the drawn ground. */
	FVector Drawn(double At) const;

	/** What the operator edits; it flies with HitForm. */
	FGolfForm Form;
	/** Why the last hit was refused. Empty after a good one. */
	FString Problem;

	double Time = 0.0;
	double Speed = 1.0;
	bool bPaused = false;

protected:
	virtual void BeginPlay() override;
	virtual void EndPlay(const EEndPlayReason::Type Reason) override;

private:
	struct FCapture
	{
		EGolfView View;
		FString Name;
		double Time;
		/** Only for the free view: place and direction. */
		TOptional<FTransform> Eye;
		/** click:x:y on the panel sheet or key:Name, sent through the real input path. */
		FString Action;
	};

	void Keys();
	void AimCamera(float DeltaSeconds);
	void DrawTrace();
	void RunCaptures(float DeltaSeconds);
	void Act(const FString& Action) const;

	UPROPERTY()
	TObjectPtr<UStaticMeshComponent> Ball;

	UPROPERTY()
	TObjectPtr<UProceduralMeshComponent> Trace;

	UPROPERTY()
	TObjectPtr<UMaterialInstanceDynamic> TracePaint;

	UPROPERTY()
	TObjectPtr<ACameraActor> Camera;

	TSharedPtr<SGolfPanel> Panel;
	FGolfForm Flown;
	TArray<FGolfRecord> Records;
	int32 ShownNumber = 0;
	int32 LastNumber = 0;
	FGolfGame Game;
	FGolfOutcome Outcome;
	int32 CountFrom = 0;
	bool bWaiting = false;
	FQuat Aim() const;
	/** Makes a result the current shot and starts it. */
	void Adopt(const FGolfShotResult& Result, const FGolfShotInput& Input);
	FGolfShotInput LastInput;
	FGolfShotResult Shot;
	TArray<FQuat> Attitude;
	EGolfView View = EGolfView::Tee;
	bool bCut = true;

	TArray<FCapture> Captures;
	FString CaptureFolder;
	int32 CaptureFrame = 0;
	double CaptureSeconds = 0.0;
};

UCLASS()
class AGCFiveGameMode : public AGameModeBase
{
	GENERATED_BODY()

public:
	AGCFiveGameMode();

protected:
	virtual void BeginPlay() override;
};
