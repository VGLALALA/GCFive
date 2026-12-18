#pragma once

#include "CoreMinimal.h"

DECLARE_LOG_CATEGORY_EXTERN(LogGCFive, Log, All);

/** True once the Rust trajectory DLL is loaded and its interface version matches. */
bool IsTrajectoryLibraryReady();
