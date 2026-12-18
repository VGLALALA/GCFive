#include "GCFive.h"

#include "HAL/PlatformProcess.h"
#include "Misc/Paths.h"
#include "Modules/ModuleManager.h"
#include "golf_trajectory_ffi.h"

DEFINE_LOG_CATEGORY(LogGCFive);

static bool bTrajectoryReady = false;

bool IsTrajectoryLibraryReady()
{
	return bTrajectoryReady;
}

class FGCFiveModule : public FDefaultGameModuleImpl
{
	void* Library = nullptr;

	virtual void StartupModule() override
	{
		// The library is delay-loaded, so it must be loaded from the project folder before use.
		const FString Path = FPaths::ConvertRelativePathToFull(
			FPaths::ProjectDir() / TEXT("Binaries/Win64/golf_trajectory_ffi.dll"));
		Library = FPlatformProcess::GetDllHandle(*Path);
		if (!Library)
		{
			UE_LOG(LogGCFive, Error, TEXT("Cannot load %s"), *Path);
			return;
		}
		const uint32 Version = golf_abi_version();
		if (Version != GOLF_ABI_VERSION)
		{
			UE_LOG(LogGCFive, Error, TEXT("Trajectory library has interface %u, expected %u"), Version, GOLF_ABI_VERSION);
			return;
		}
		bTrajectoryReady = true;
	}

	virtual void ShutdownModule() override
	{
		bTrajectoryReady = false;
		if (Library)
		{
			FPlatformProcess::FreeDllHandle(Library);
			Library = nullptr;
		}
	}
};

IMPLEMENT_PRIMARY_GAME_MODULE(FGCFiveModule, GCFive, "GCFive");
