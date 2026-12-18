#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "RangeWorld.generated.h"

class UInstancedSkinnedMeshComponent;
class UInstancedStaticMeshComponent;
class UMaterialInstanceDynamic;
class UMaterialInterface;
class UProceduralMeshComponent;
class UStaticMesh;
class UStaticMeshComponent;

/** The whole range: ground, turf, trees, greens, flags, signs, light and sky. */
UCLASS()
class ARangeWorld : public AActor
{
	GENERATED_BODY()

public:
	ARangeWorld();
	virtual void Tick(float DeltaSeconds) override;

	/** Moves the flag and hole of a green, in metres downrange and right. */
	void PlacePin(int32 Target, const FVector2D& AtM);

	static UMaterialInstanceDynamic* Paint(UObject* Owner, const FLinearColor& Color, float Roughness, const TCHAR* Material = TEXT("M_Paint"));

protected:
	virtual void BeginPlay() override;

private:
	void BuildGround();
	void BuildForest();
	void BuildProps();
	void BuildSky();
	/** Covers the mown area with real blades. */
	void LayField();
	/** Puts the scanned clumps around the camera, where single plants can be seen. */
	void LayNear(const FVector& Eye);
	UInstancedStaticMeshComponent* Instances(UStaticMesh* Mesh, UMaterialInterface* Material, bool bShadow);

	UPROPERTY()
	TObjectPtr<UProceduralMeshComponent> Ground;

	UPROPERTY()
	TObjectPtr<UInstancedStaticMeshComponent> NearTurf;

	UPROPERTY()
	TObjectPtr<UInstancedStaticMeshComponent> NearRough;

	/** Pole, flag and hole of each green in turn. */
	UPROPERTY()
	TArray<TObjectPtr<UStaticMeshComponent>> PinParts;

	FIntPoint NearCell = FIntPoint(MAX_int32, MAX_int32);
};
