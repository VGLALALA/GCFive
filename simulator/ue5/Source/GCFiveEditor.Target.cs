using UnrealBuildTool;

public class GCFiveEditorTarget : TargetRules
{
	public GCFiveEditorTarget(TargetInfo Target) : base(Target)
	{
		Type = TargetType.Editor;
		DefaultBuildSettings = BuildSettingsVersion.V8;
		IncludeOrderVersion = EngineIncludeOrderVersion.Unreal5_9;
		ExtraModuleNames.Add("GCFive");
	}
}
