using System.IO;
using UnrealBuildTool;

public class GCFive : ModuleRules
{
	public GCFive(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
		PublicDependencyModuleNames.AddRange(new[] { "Core", "CoreUObject", "Engine", "InputCore", "ProceduralMeshComponent" });
		PrivateDependencyModuleNames.AddRange(new[] { "Json", "Slate", "SlateCore" });

		// Rust trajectory model, built from Native/ by BuildNative.ps1.
		string Dir = Path.GetFullPath(Path.Combine(ModuleDirectory, "../../ThirdParty/GolfTrajectory"));
		PrivateIncludePaths.Add(Dir);
		PublicAdditionalLibraries.Add(Path.Combine(Dir, "golf_trajectory_ffi.dll.lib"));
		PublicDelayLoadDLLs.Add("golf_trajectory_ffi.dll");
		RuntimeDependencies.Add("$(BinaryOutputDir)/golf_trajectory_ffi.dll", Path.Combine(Dir, "golf_trajectory_ffi.dll"));
	}
}
