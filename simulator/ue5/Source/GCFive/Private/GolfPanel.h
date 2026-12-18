#pragma once

#include "CoreMinimal.h"
#include "Widgets/SCompoundWidget.h"

struct FGolfForm;
class AGolfShotActor;
class SVerticalBox;

enum class EGolfPane : uint8 { None, Table, Form, Pick, Game };

/**
 * The screen: up to eight chosen numbers on the left, the shots of the session on the right, the
 * controls along the bottom, and one pane at a time over the range. Laid out on 1600 x 900 units and scaled.
 */
class SGolfPanel : public SCompoundWidget
{
public:
	SLATE_BEGIN_ARGS(SGolfPanel) {}
	SLATE_END_ARGS()

	static constexpr int32 MaxTiles = 8;

	void Construct(const FArguments& Args, AGolfShotActor* InRange);

	void ToggleTable() { Toggle(EGolfPane::Table); }
	void ToggleForm() { Toggle(EGolfPane::Form); }
	void TogglePick() { Toggle(EGolfPane::Pick); }
	void ToggleGame() { Toggle(EGolfPane::Game); }
	void ToggleHidden();
	bool IsTable() const { return Pane == EGolfPane::Table; }
	bool IsForm() const { return Pane == EGolfPane::Form; }
	/** No pane covers the range. */
	bool IsClear() const { return Pane == EGolfPane::None; }
	bool IsPick() const { return Pane == EGolfPane::Pick; }
	const TArray<FString>& GetTiles() const { return Tiles; }
	/** Screen position of a point on the 1600 x 900 sheet. */
	FVector2f ToScreen(const FVector2f& At) const;

private:
	void Toggle(EGolfPane Which) { Pane = Pane == Which ? EGolfPane::None : Which; }
	void SetTiles(const TArray<FString>& Ids);
	void ToggleTile(const FString& Id);
	TSharedRef<SWidget> Controls();
	TSharedRef<SWidget> Menu();
	TSharedRef<SWidget> History();
	TSharedRef<SWidget> Form();
	TSharedRef<SWidget> Pick();
	TSharedRef<SWidget> GamePane();
	void Row(SVerticalBox& Box, const TCHAR* Name, double FGolfForm::* Value, double Min, double Max, double Step, const TCHAR* Unit);
	double End() const;

	TWeakObjectPtr<AGolfShotActor> Range;
	EGolfPane Pane = EGolfPane::None;
	TArray<FString> Tiles;
};
