#include "RangeWorld.h"

#include "Components/DirectionalLightComponent.h"
#include "Components/ExponentialHeightFogComponent.h"
#include "Components/InstancedSkinnedMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/PostProcessComponent.h"
#include "Components/SkyAtmosphereComponent.h"
#include "Components/SkyLightComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Components/TextRenderComponent.h"
#include "Components/VolumetricCloudComponent.h"
#include "Engine/SkeletalMesh.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "GCFive.h"
#include "Async/ParallelFor.h"
#include "Materials/MaterialInstanceDynamic.h"
#include "Misc/Paths.h"
#include "ProceduralMeshComponent.h"
#include "RangeLayout.h"

namespace
{
	const TCHAR* Plants = TEXT("/ProceduralVegetationEditor/SampleAssets/StarterContent/");

	template <class T>
	T* Load(const FString& Folder, const FString& Name)
	{
		T* Asset = LoadObject<T>(nullptr, *FString::Printf(TEXT("%s%s.%s"), *Folder, *Name, *FPaths::GetCleanFilename(Name)));
		if (!Asset)
		{
			UE_LOG(LogGCFive, Error, TEXT("Missing asset %s%s"), *Folder, *Name);
		}
		return Asset;
	}

	UStaticMesh* Shape(const TCHAR* Name) { return Load<UStaticMesh>(TEXT("/Engine/BasicShapes/"), Name); }
	UStaticMesh* RangeMesh(const TCHAR* Name) { return Load<UStaticMesh>(TEXT("/Game/Range/"), Name); }

	FVector OnGround(float D, float R, float Up = 0.0f)
	{
		return FVector(D, R, FRangeLayout::Get().Height(D, R) + Up) * 100.0;
	}
}

UMaterialInstanceDynamic* ARangeWorld::Paint(UObject* Owner, const FLinearColor& Color, float Roughness, const TCHAR* Material)
{
	UMaterialInstanceDynamic* M = UMaterialInstanceDynamic::Create(Load<UMaterialInterface>(TEXT("/Game/Range/"), Material), Owner);
	M->SetVectorParameterValue(TEXT("Color"), Color);
	M->SetScalarParameterValue(TEXT("Roughness"), Roughness);
	return M;
}

ARangeWorld::ARangeWorld()
{
	PrimaryActorTick.bCanEverTick = true;
	PrimaryActorTick.TickGroup = TG_PostUpdateWork;
	RootComponent = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
}

UInstancedStaticMeshComponent* ARangeWorld::Instances(UStaticMesh* Mesh, UMaterialInterface* Material, bool bShadow)
{
	UInstancedStaticMeshComponent* C = NewObject<UInstancedStaticMeshComponent>(this);
	C->SetMobility(EComponentMobility::Movable);
	C->SetStaticMesh(Mesh);
	if (Material)
	{
		C->SetMaterial(0, Material);
	}
	C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	C->SetCastShadow(bShadow);
	C->SetupAttachment(RootComponent);
	C->RegisterComponent();
	return C;
}

void ARangeWorld::BeginPlay()
{
	Super::BeginPlay();
	const double Start = FPlatformTime::Seconds();
	BuildSky();
	BuildGround();
	BuildForest();
	BuildProps();
	UE_LOG(LogGCFive, Display, TEXT("Range built in %.2f s"), FPlatformTime::Seconds() - Start);
}

void ARangeWorld::BuildGround()
{
	// Fine steps wherever grass grows, so that no blade sinks into a coarse slope. Growing steps beyond.
	const auto Axis = [](float From, float To, float Step, float Min, float Max)
	{
		TArray<float> A;
		for (float X = From; X <= To + 0.001f; X += Step)
		{
			A.Add(X);
		}
		TArray<float> Low;
		for (float X = From, S = Step; X > Min;)
		{
			S *= 1.06f;
			X -= S;
			Low.Insert(X, 0);
		}
		for (float X = A.Last(), S = Step; X < Max;)
		{
			S *= 1.06f;
			X += S;
			A.Add(X);
		}
		Low.Append(A);
		return Low;
	};
	const TArray<float> Ds = Axis(-50, 376, 0.5f, -900, 2600);
	const TArray<float> Rs = Axis(-108, 108, 0.4f, -1700, 1700);
	const FRangeLayout& L = FRangeLayout::Get();
	const int32 NR = Rs.Num(), ND = Ds.Num();

	TArray<FVector> Positions, Normals;
	TArray<FVector2D> UV0, Near, Far;
	TArray<int32> Triangles;
	Positions.SetNumUninitialized(ND * NR);
	Normals.SetNumUninitialized(ND * NR);
	UV0.SetNumUninitialized(ND * NR);
	Near.SetNumUninitialized(ND * NR);
	Far.SetNumUninitialized(ND * NR);
	ParallelFor(ND, [&](int32 i)
	{
		for (int32 j = 0; j < NR; ++j)
		{
			const float D = Ds[i], R = Rs[j];
			const int32 k = i * NR + j;
			const FRangeZones Z = L.Zones(D, R);
			Positions[k] = FVector(D, R, L.Height(D, R)) * 100.0;
			constexpr float E = 0.15f;
			Normals[k] = FVector(L.Height(D - E, R) - L.Height(D + E, R), L.Height(D, R - E) - L.Height(D, R + E), 2 * E).GetSafeNormal();
			UV0[k] = FVector2D(D, R);
			// The mown tee line in front of and behind the ball counts as fairway in the picture.
			const float Tee = FMath::Min3(D + 9.0f, 9.0f - D, 40.0f - FMath::Abs(R));
			Near[k] = FVector2D(Z.Green, Z.Sand);
			Far[k] = FVector2D(FMath::Max(Z.Fairway, Tee), Z.Wild);
		}
	});
	Triangles.Reserve((ND - 1) * (NR - 1) * 6);
	for (int32 i = 0; i + 1 < ND; ++i)
	{
		for (int32 j = 0; j + 1 < NR; ++j)
		{
			const int32 A = i * NR + j, B = A + 1, C = A + NR, D = C + 1;
			Triangles.Append({A, B, C, B, D, C});
		}
	}
	Ground = NewObject<UProceduralMeshComponent>(this);
	Ground->SetupAttachment(RootComponent);
	Ground->SetCollisionEnabled(ECollisionEnabled::NoCollision);
	Ground->RegisterComponent();
	Ground->CreateMeshSection(0, Positions, Triangles, Normals, UV0, Near, Far, TArray<FVector2D>(), TArray<FColor>(), TArray<FProcMeshTangent>(), false);
	Ground->SetMaterial(0, Load<UMaterialInterface>(TEXT("/Game/Range/"), TEXT("M_Ground")));
	UE_LOG(LogGCFive, Display, TEXT("Ground: %d vertices"), Positions.Num());

	NearTurf = Instances(RangeMesh(TEXT("near_turf")), nullptr, false);
	NearTurf->SetNumCustomDataFloats(1);
	NearRough = Instances(RangeMesh(TEXT("near_rough")), nullptr, false);
	NearRough->SetNumCustomDataFloats(1);
	LayField();

	// Tall grass outside the mown area.
	UInstancedStaticMeshComponent* Wild = Instances(RangeMesh(TEXT("wild_tuft")), nullptr, true);
	Wild->SetNumCustomDataFloats(1);
	Wild->SetCullDistances(9000, 22000);
	FRandomStream Random(7);
	TArray<FTransform> Tufts;
	for (float D = -40; D < 420; D += 0.8f)
	{
		for (float R = -125; R < 125; R += 0.8f)
		{
			const float X = D + Random.FRandRange(-0.4f, 0.4f), Y = R + Random.FRandRange(-0.4f, 0.4f);
			const float Out = L.Zones(X, Y).Wild;
			const float Shade = FMath::GetMappedRangeValueClamped(FVector2f(12.0f, 26.0f), FVector2f(1.0f, 0.22f), Out);
			if (Out > 0.5f && Random.FRand() < Shade * FMath::Min(1.0f, 0.25f + Out * 0.08f) * L.Fbm(X * 0.12f, Y * 0.12f, 2) * 1.5f)
			{
				const float S = Random.FRandRange(0.6f, 1.35f);
				Tufts.Add(FTransform(FRotator(0, Random.FRand() * 360, 0), OnGround(X, Y, -0.02f), FVector(S, S, S * FMath::Min(1.0f, 0.45f + Out * 0.08f))));
			}
		}
	}
	Wild->AddInstances(Tufts, false);
	for (int32 i = 0; i < Tufts.Num(); ++i)
	{
		Wild->SetCustomDataValue(i, 0, 3.0f, false);
	}
	Wild->MarkRenderStateDirty();
	UE_LOG(LogGCFive, Display, TEXT("Tall grass: %d tufts"), Tufts.Num());
}

namespace
{
	/** Patches of one grass in the three mesh sizes: 1, 0.5 and 0.25 m. */
	struct FPatches
	{
		TArray<FTransform> At[3];
		TArray<float> Kind[3];

		void Add(float Size, const FTransform& T, float K)
		{
			const int32 i = Size > 0.75f ? 0 : Size > 0.375f ? 1 : 2;
			At[i].Add(T);
			Kind[i].Add(K);
		}

		void Place(UInstancedStaticMeshComponent* C, int32 i) const
		{
			C->ClearInstances();
			C->AddInstances(At[i], false);
			for (int32 k = 0; k < Kind[i].Num(); ++k)
			{
				C->SetCustomDataValue(k, 0, Kind[i][k], k + 1 == Kind[i].Num());
			}
		}

		int32 Num() const { return At[0].Num() + At[1].Num() + At[2].Num(); }
	};

	/** Adds a patch centred on a point to the mown or the rough list, if grass grows there. */
	void AddPatch(float D, float R, float Size, FPatches& Short, FPatches& Long)
	{
		const FRangeLayout& L = FRangeLayout::Get();
		const FRangeZones Z = L.Zones(D, R);
		const bool bTee = FMath::Abs(D) < 9.0f && FMath::Abs(R) < 40.0f;
		const float Edge = FMath::Min(FMath::Abs(Z.Green), bTee ? 99.0f : FMath::Abs(Z.Fairway));
		if ((Size > 0.3f && FMath::Abs(Z.Sand) < 1.1f * Size) || (Size > 0.6f && Edge < Size))
		{
			// Smaller pieces follow the edges of bunkers, greens and the fairway.
			const float Q = Size / 4;
			for (const FVector2f& O : {FVector2f(-Q, -Q), FVector2f(-Q, Q), FVector2f(Q, -Q), FVector2f(Q, Q)})
			{
				AddPatch(D + O.X, R + O.Y, Size / 2, Short, Long);
			}
			return;
		}
		if (Z.Sand > -0.3f * Size)
		{
			return;
		}
		// The rough ends unevenly where the wild grass begins.
		const float Ragged = FRangeLayout::Fbm(D * 0.23f, R * 0.23f, 3) * 7.0f - 3.5f;
		float Kind = 1.0f, Tall = 1.0f;
		FPatches* To = &Long;
		if (Z.Wild > Ragged)
		{
			// Low dry grass, in clumps and thinning out under the trees.
			const float Thin = FMath::GetMappedRangeValueClamped(FVector2f(6.0f, 24.0f), FVector2f(0.30f, 0.62f), Z.Wild);
			const float Clump = FRangeLayout::Fbm(D * 0.31f + 50.0f, R * 0.31f, 3);
			if (Z.Wild > 36.0f || Clump < Thin)
			{
				return;
			}
			Kind = 4.0f;
			Tall = 0.8f + Clump;
		}
		else if (Z.Green > 0.0f)
		{
			Kind = 2.0f;
			Tall = 0.20f;
			To = &Short;
		}
		else if (Z.Fairway > 0.0f || bTee || Z.Green > -1.0f)
		{
			Kind = 0.0f;
			Tall = 0.62f;
			To = &Short;
		}
		// Patches thin out over the next cell and so join evenly. Any angle and a small shift hide
		// the repeat and the rows; edge pieces stay in place.
		const float Pick = FRangeLayout::Noise(D * 7.7f, R * 5.3f), Pick2 = FRangeLayout::Noise(D * 3.1f + 9.0f, R * 9.7f);
		const float Shift = Size > 0.75f && Z.Sand < -3.0f && Edge > 2.0f ? 0.5f : 0.0f;
		const float X = D + (Pick - 0.5f) * Shift, Y = R + (Pick2 - 0.5f) * Shift;
		const FVector Up = FVector(L.Height(X - 0.5f, Y) - L.Height(X + 0.5f, Y), L.Height(X, Y - 0.5f) - L.Height(X, Y + 0.5f), 1).GetSafeNormal();
		const FQuat Turn = FQuat::FindBetweenNormals(FVector::UpVector, Up) * FQuat(FVector::UpVector, FMath::Frac(Pick * 37.0f) * UE_TWO_PI);
		To->Add(Size, FTransform(Turn, OnGround(X, Y), FVector(1, 1, Tall)), Kind);
	}
}

void ARangeWorld::LayField()
{
	FPatches Short, Long;
	for (int32 i = -60; i < 378; ++i)
	{
		for (int32 j = -108; j < 108; ++j)
		{
			AddPatch(i + 0.5f, j + 0.5f, 1.0f, Short, Long);
		}
	}
	const int32 Sizes[] = {100, 50, 25};
	for (int32 s = 0; s < 3; ++s)
	{
		UInstancedStaticMeshComponent* Turf = Instances(RangeMesh(*FString::Printf(TEXT("turf_%d"), Sizes[s])), nullptr, false);
		Turf->SetNumCustomDataFloats(1);
		Short.Place(Turf, s);
		UInstancedStaticMeshComponent* Rough = Instances(RangeMesh(*FString::Printf(TEXT("rough_%d"), Sizes[s])), nullptr, false);
		Rough->SetNumCustomDataFloats(1);
		Long.Place(Rough, s);
	}
	UE_LOG(LogGCFive, Display, TEXT("Turf: %d mown and %d rough patches"), Short.Num(), Long.Num());
}

void ARangeWorld::LayNear(const FVector& Eye)
{
	constexpr int32 TurfReach = 4, RoughReach = 8;
	const float D0 = Eye.X / 100.0, R0 = Eye.Y / 100.0;
	const bool bHigh = Eye.Z / 100.0 - FRangeLayout::Get().Height(D0, R0) > 0.8;
	const FIntPoint Cell = bHigh ? FIntPoint(MAX_int32 - 1, 0) : FIntPoint(FMath::FloorToInt(D0), FMath::FloorToInt(R0));
	if (Cell == NearCell)
	{
		return;
	}
	NearCell = Cell;
	FPatches Short, Long, Skip;
	for (int32 i = -RoughReach; !bHigh && i <= RoughReach; ++i)
	{
		for (int32 j = -RoughReach; j <= RoughReach; ++j)
		{
			if (i * i + j * j <= RoughReach * RoughReach)
			{
				AddPatch(Cell.X + i + 0.5f, Cell.Y + j + 0.5f, 1.0f, i * i + j * j <= TurfReach * TurfReach ? Short : Skip, Long);
			}
		}
	}
	// The scanned clumps come as whole patches only; the solid blades cover the edges.
	Short.Place(NearTurf, 0);
	Long.Place(NearRough, 0);
}

void ARangeWorld::Tick(float DeltaSeconds)
{
	Super::Tick(DeltaSeconds);
	const APlayerController* Player = GetWorld()->GetFirstPlayerController();
	if (Player && Player->PlayerCameraManager && NearTurf)
	{
		LayNear(Player->PlayerCameraManager->GetCameraLocation());
	}
}

void ARangeWorld::BuildForest()
{
	struct FKind { const TCHAR* Name; float Min, Max; TArray<FTransform> At; };
	FKind Kinds[] = {
		{TEXT("ConiferTree_01/PVE_Conifer_01"), 0.55f, 1.05f, {}},
		{TEXT("DeciduousTree_01/PVE_Deciduous_Tree_01"), 0.85f, 1.45f, {}},
		{TEXT("Deciduous_Shrub_01/PVE_Deciduous_Shrub_01"), 0.6f, 1.3f, {}}};
	FRandomStream Random(11);
	const auto Plant = [&](int32 Kind, float D, float R)
	{
		const float S = Random.FRandRange(Kinds[Kind].Min, Kinds[Kind].Max);
		const FRotator Turn(Random.FRandRange(-2, 2), Random.FRand() * 360, Random.FRandRange(-2, 2));
		Kinds[Kind].At.Add(FTransform(Turn, OnGround(D, R, -0.12f), FVector(S, S, S * Random.FRandRange(0.92f, 1.12f))));
	};
	for (float D = -150; D < 1100; D += 5.5f)
	{
		for (float R = -520; R < 520; R += 5.5f)
		{
			const float X = D + Random.FRandRange(-2.4f, 2.4f), Y = R + Random.FRandRange(-2.4f, 2.4f);
			// Distance outside the open range. Nothing grows near the tee or in front of it.
			const float Edge = 80.0f + 9.0f * FMath::Sin(X * 0.045f) + 7.0f * FMath::Sin(X * 0.017f + FMath::Sign(Y) * 2.0f);
			const float Out = FMath::Max3(FMath::Abs(Y) - Edge, X - 352.0f, -45.0f - X);
			if (Out < 0)
			{
				continue;
			}
			// Far trees are only seen from outside, so the wood gets thinner with distance.
			const float Thin = Out < 45 ? 0.62f : Out < 160 ? 0.26f : 0.12f;
			const float Clump = FMath::SmoothStep(0.30f, 0.55f, FRangeLayout::Fbm(X * 0.02f + 9, Y * 0.02f, 3));
			if (Random.FRand() > Thin * (0.35f + 0.65f * Clump))
			{
				continue;
			}
			const float Leafy = FRangeLayout::Fbm(X * 0.013f, Y * 0.013f + 30, 2) + (Out < 14 ? 0.12f : 0.0f);
			Plant(Leafy + Random.FRandRange(-0.13f, 0.13f) > 0.53f ? 1 : 0, X, Y);
			if (Out < 22 && Random.FRand() < 0.75f)
			{
				Plant(2, X + Random.FRandRange(-3, 3), Y - FMath::Sign(Y) * Random.FRandRange(0, 4));
			}
		}
	}
	for (FKind& K : Kinds)
	{
		USkeletalMesh* Mesh = Load<USkeletalMesh>(Plants, K.Name);
		if (!Mesh)
		{
			continue;
		}
		UInstancedSkinnedMeshComponent* C = NewObject<UInstancedSkinnedMeshComponent>(this);
		C->SetMobility(EComponentMobility::Movable);
		C->SetupAttachment(RootComponent);
		C->SetSkinnedAssetAndUpdate(Mesh);
		C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		C->RegisterComponent();
		TArray<int32> Still;
		Still.Init(0, K.At.Num());
		C->AddInstances(K.At, Still, false);
		UE_LOG(LogGCFive, Display, TEXT("%s: %d"), K.Name, K.At.Num());
	}
}

void ARangeWorld::PlacePin(int32 Target, const FVector2D& AtM)
{
	const FVector Hole = OnGround(AtM.X, AtM.Y);
	const double Up[] = {115.0, 228.0, 0.35};
	for (int32 i = 0; i < 3 && PinParts.IsValidIndex(Target * 3 + i); ++i)
	{
		PinParts[Target * 3 + i]->SetWorldLocation(Hole + FVector(0, 0, Up[i]));
	}
}

void ARangeWorld::BuildProps()
{
	const FRangeLayout& L = FRangeLayout::Get();
	UStaticMesh* Cylinder = Shape(TEXT("Cylinder"));
	UStaticMesh* Cube = Shape(TEXT("Cube"));
	UStaticMesh* BallMesh = RangeMesh(TEXT("golf_ball"));
	UMaterialInterface* White = Paint(this, FLinearColor(0.78f, 0.78f, 0.75f), 0.4f);
	UMaterialInterface* Wood = Paint(this, FLinearColor(0.11f, 0.062f, 0.03f), 0.75f);

	const auto Part = [&](UStaticMesh* Mesh, UMaterialInterface* M, const FTransform& T)
	{
		UStaticMeshComponent* C = NewObject<UStaticMeshComponent>(this);
		C->SetMobility(EComponentMobility::Movable);
		C->SetStaticMesh(Mesh);
		C->SetMaterial(0, M);
		C->SetCollisionEnabled(ECollisionEnabled::NoCollision);
		C->SetupAttachment(RootComponent);
		C->SetWorldTransform(T);
		C->RegisterComponent();
		return C;
	};
	const auto Text = [&](const FString& S, const FVector& At, float Size, const FColor& Color)
	{
		UTextRenderComponent* C = NewObject<UTextRenderComponent>(this);
		C->SetMobility(EComponentMobility::Movable);
		C->SetText(FText::FromString(S));
		C->SetWorldSize(Size);
		C->SetTextRenderColor(Color);
		C->SetHorizontalAlignment(EHTA_Center);
		C->SetVerticalAlignment(EVRTA_TextCenter);
		C->SetupAttachment(RootComponent);
		C->SetWorldLocationAndRotation(At, FRotator(0, 180, 0));
		C->RegisterComponent();
	};

	const FLinearColor Flags[] = {{0.62f, 0.02f, 0.02f}, {0.75f, 0.47f, 0.01f}, {0.02f, 0.07f, 0.45f}};
	for (int32 i = 0; i < L.Targets.Num(); ++i)
	{
		const FRangeTarget& T = L.Targets[i];
		const FVector Hole = OnGround(T.Green.D, T.Green.R);
		PinParts.Add(Part(Cylinder, White, FTransform(FQuat::Identity, Hole + FVector(0, 0, 115), FVector(0.022, 0.022, 2.3))));
		PinParts.Add(Part(RangeMesh(TEXT("flag")), Paint(this, Flags[i % 3], 0.85f, TEXT("M_Cloth")),
			FTransform(FRotator(0, 65 + i * 9, 0), Hole + FVector(0, 0, 228), FVector(1.25))));
		PinParts.Add(Part(Cylinder, Paint(this, FLinearColor(0.004f, 0.004f, 0.004f), 0.9f), FTransform(FQuat::Identity, Hole + FVector(0, 0, 0.35), FVector(0.108, 0.108, 0.006))));

		// Wooden distance board at the edge of the rough.
		const float R = -51.0f;
		const FVector Foot = OnGround(T.Green.D, R);
		const double W = 190 + i * 34, H = W * 0.55;
		for (const double Side : {-0.36, 0.36})
		{
			Part(Cube, Wood, FTransform(FQuat::Identity, Foot + FVector(6, Side * W, 60 + H * 0.5), FVector(0.1, 0.1, 1.2 + H / 100)));
		}
		Part(Cube, Paint(this, FLinearColor(0.012f, 0.05f, 0.025f), 0.6f), FTransform(FQuat::Identity, Foot + FVector(0, 0, 110 + H * 0.5), FVector(0.05, W / 100, H / 100)));
		Text(FString::FromInt(T.Yards), Foot + FVector(-3.2, 0, 110 + H * 0.5), H * 0.82, FColor(245, 243, 232));
	}

	// Range balls, thickest short of the targets.
	FRandomStream Random(5);
	UInstancedStaticMeshComponent* Balls = Instances(BallMesh, Paint(this, FLinearColor(0.8f, 0.8f, 0.76f), 0.3f, TEXT("M_Ball")), true);
	TArray<FTransform> At;
	for (int32 i = 0; i < 900; ++i)
	{
		const FRangeEllipse& G = L.Targets[Random.RandRange(0, L.Targets.Num() - 1)].Green;
		const float D = G.D + Random.FRandRange(-1, 1) * Random.FRand() * 34 - 4, R = G.R + Random.FRandRange(-1, 1) * Random.FRand() * 42;
		if (D > 12)
		{
			At.Add(FTransform(FRotator(Random.FRand() * 360, Random.FRand() * 360, 0), OnGround(D, R, 0.020f)));
		}
	}
	// A pyramid of balls beside the tee.
	const FVector Pile = OnGround(0.15f, 0.95f);
	constexpr double B = 4.267;
	for (int32 Layer = 0; Layer < 5; ++Layer)
	{
		const int32 N = 5 - Layer;
		for (int32 a = 0; a < N; ++a)
		{
			for (int32 b = 0; b < N; ++b)
			{
				At.Add(FTransform(FRotator(Random.FRand() * 360, Random.FRand() * 360, 0),
					Pile + FVector((a - (N - 1) * 0.5) * B, (b - (N - 1) * 0.5) * B, B * 0.5 + Layer * B * 0.7071)));
			}
		}
	}
	Balls->AddInstances(At, false);

	UMaterialInterface* Marker = Paint(this, FLinearColor(0.015f, 0.06f, 0.38f), 0.35f);
	for (const float R : {-2.3f, 2.3f})
	{
		Part(Shape(TEXT("Sphere")), Marker, FTransform(FQuat::Identity, OnGround(0.25f, R, 0.06f), FVector(0.14)));
	}
}

void ARangeWorld::BuildSky()
{
	UDirectionalLightComponent* Sun = NewObject<UDirectionalLightComponent>(this);
	Sun->SetMobility(EComponentMobility::Movable);
	Sun->SetupAttachment(RootComponent);
	Sun->SetIntensity(95000.0f);
	Sun->SetAtmosphereSunLight(true);
	Sun->LightSourceAngle = 0.54f;
	Sun->bCastCloudShadows = true;
	Sun->CloudShadowStrength = 0.6f;
	Sun->SetWorldRotation(FRotator(-34, 62, 0));
	Sun->RegisterComponent();

	USkyAtmosphereComponent* Air = NewObject<USkyAtmosphereComponent>(this);
	Air->SetupAttachment(RootComponent);
	Air->RegisterComponent();

	UVolumetricCloudComponent* Clouds = NewObject<UVolumetricCloudComponent>(this);
	Clouds->SetupAttachment(RootComponent);
	Clouds->SetMaterial(Load<UMaterialInterface>(TEXT("/Engine/EngineSky/VolumetricClouds/"), TEXT("m_SimpleVolumetricCloud_Inst")));
	Clouds->RegisterComponent();

	USkyLightComponent* Sky = NewObject<USkyLightComponent>(this);
	Sky->SetMobility(EComponentMobility::Movable);
	Sky->SetupAttachment(RootComponent);
	Sky->bRealTimeCapture = true;
	Sky->RegisterComponent();

	UExponentialHeightFogComponent* Haze = NewObject<UExponentialHeightFogComponent>(this);
	Haze->SetupAttachment(RootComponent);
	Haze->SetFogDensity(0.0035f);
	Haze->SetFogHeightFalloff(0.06f);
	Haze->RegisterComponent();

	UPostProcessComponent* Look = NewObject<UPostProcessComponent>(this);
	Look->SetupAttachment(RootComponent);
	Look->bUnbound = true;
	FPostProcessSettings& P = Look->Settings;
	// Daylight exposure in EV100, with a little room for the camera to adapt.
	P.bOverride_AutoExposureMinBrightness = P.bOverride_AutoExposureMaxBrightness = true;
	P.AutoExposureMinBrightness = 13.0f;
	P.AutoExposureMaxBrightness = 14.2f;
	P.bOverride_AutoExposureBias = true;
	P.AutoExposureBias = 0.6f;
	P.bOverride_MotionBlurAmount = true;
	P.MotionBlurAmount = 0.15f;
	P.bOverride_BloomIntensity = true;
	P.BloomIntensity = 0.35f;
	P.bOverride_VignetteIntensity = true;
	P.VignetteIntensity = 0.2f;
	Look->RegisterComponent();
}
