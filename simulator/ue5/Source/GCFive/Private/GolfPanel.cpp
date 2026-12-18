#include "GolfPanel.h"

#include "Brushes/SlateRoundedBoxBrush.h"
#include "Engine/World.h"
#include "Fonts/CompositeFont.h"
#include "Fonts/FontMeasure.h"
#include "Framework/Application/SlateApplication.h"
#include "GameFramework/PlayerController.h"
#include "GolfForm.h"
#include "GolfGame.h"
#include "GolfMetrics.h"
#include "GolfShotActor.h"
#include "HAL/FileManager.h"
#include "Misc/ConfigCacheIni.h"
#include "Misc/Paths.h"
#include "RangeLayout.h"
#include "Rendering/DrawElements.h"
#include "Styling/CoreStyle.h"
#include "Widgets/Input/SButton.h"
#include "Widgets/Input/SSlider.h"
#include "Widgets/Input/SSpinBox.h"
#include "Widgets/Layout/SBorder.h"
#include "Widgets/Layout/SBox.h"
#include "Widgets/Layout/SScaleBox.h"
#include "Widgets/Layout/SUniformGridPanel.h"
#include "Widgets/SBoxPanel.h"
#include "Widgets/SLeafWidget.h"
#include "Widgets/SOverlay.h"
#include "Widgets/Text/STextBlock.h"

namespace
{
	constexpr float W = 1600.0f, H = 900.0f;
	// Tiles on the left, shots on the right, controls along the bottom.
	constexpr float Edge = 42, BarY = 24, BarH = 48, TileW = 140, TileH = 106, Gap = 10, TilesW = 2 * TileW + Gap, TilesY = 88;
	constexpr float ShotsW = 230, ShotsX = W - Edge - ShotsW, PaneX = 360, PaneW = W - Edge - PaneX, FootY = 826, FootH = 44;
	constexpr double Yd = 1.0 / 0.9144, Ft = 1.0 / 0.3048;

	FLinearColor Hex(uint32 Rgb, float Alpha = 1.0f)
	{
		FLinearColor C = FLinearColor::FromSRGBColor(FColor(Rgb >> 16, (Rgb >> 8) & 255, Rgb & 255));
		C.A = Alpha;
		return C;
	}
	constexpr uint32 Back = 0x212121, Sheeted = 0x191919, Raised = 0x3A3A3A, Accent = 0xEC691A, Burnt = 0x471A08, Grey = 0xA3A3A3, Amber = 0xF2C14E;

	enum class EFace { Narrow, Text, Bold };

	/** Px is the text height in panel units. Oswald and Lato from Content/Fonts, else the engine's Roboto. */
	FSlateFontInfo Font(EFace Face, float Px)
	{
		static TSharedPtr<const FCompositeFont> Faces[3];
		const int32 i = static_cast<int32>(Face);
		if (!Faces[i])
		{
			const TCHAR* Wanted[] = {TEXT("Oswald-SemiBold.ttf"), TEXT("Lato-Regular.ttf"), TEXT("Lato-Bold.ttf")};
			const TCHAR* Spare[] = {TEXT("Roboto-BoldCondensed.ttf"), TEXT("Roboto-Regular.ttf"), TEXT("Roboto-Bold.ttf")};
			const FString Own = FPaths::ProjectContentDir() / TEXT("Fonts") / Wanted[i];
			const FString File = IFileManager::Get().FileExists(*Own) ? Own : FPaths::EngineContentDir() / TEXT("Slate/Fonts") / Spare[i];
			Faces[i] = MakeShared<FCompositeFont>(NAME_None, File, EFontHinting::Default, EFontLoadingPolicy::LazyLoad);
		}
		return FSlateFontInfo(Faces[i], Px * 0.75f);
	}

	const FSlateBrush* Round()
	{
		static const FSlateRoundedBoxBrush Brush(FLinearColor::White, 7.0f);
		return &Brush;
	}

	const FSlateBrush* Disc()
	{
		static const FSlateRoundedBoxBrush Brush(FLinearColor::White, 39.0f);
		return &Brush;
	}

	bool Reached(const FGolfMetric& M, const FGolfShotResult& R, double T)
	{
		switch (M.Stage)
		{
		case EGolfStage::Apex: return T >= R.ApexTimeS;
		case EGolfStage::Landing: return T >= R.HangTimeS;
		case EGolfStage::Rest: return T >= R.RestTimeS - 0.01;
		default: return true;
		}
	}

	/** Distance and height run along with the ball until they are final; the rest waits. */
	FString Live(const FGolfMetric& M, const AGolfShotActor& Range)
	{
		const FGolfShotResult& R = Range.GetShot();
		const FString Id = M.Id;
		if (Reached(M, R, Range.Time))
		{
			return M.Show(M.Get(Range.GetFlown(), R));
		}
		if (Id == TEXT("carry") || Id == TEXT("total"))
		{
			return M.Show(R.At(Range.Time).Position.Size2D() / 100.0 * Yd);
		}
		return Id == TEXT("apex") ? M.Show(R.At(Range.Time).Position.Z / 100.0 * Ft) : FString(TEXT("---"));
	}

	/** Draws the numbers. It takes no input. */
	class SGolfReadout : public SLeafWidget
	{
	public:
		SLATE_BEGIN_ARGS(SGolfReadout) {}
		SLATE_END_ARGS()

		void Construct(const FArguments& Args, AGolfShotActor* InRange, const SGolfPanel* InPanel)
		{
			Range = InRange;
			Panel = InPanel;
			SetVisibility(EVisibility::HitTestInvisible);
			ForceVolatile(true);
		}

		virtual FVector2D ComputeDesiredSize(float) const override { return FVector2D(W, H); }

		virtual int32 OnPaint(const FPaintArgs&, const FGeometry& G, const FSlateRect&, FSlateWindowElementList& Out, int32 Layer, const FWidgetStyle&, bool) const override
		{
			if (Range.IsValid() && !Range->GetShot().Path.IsEmpty())
			{
				FPen P{G, Out, Layer};
				Head(P);
				Club(P);
				Tiles(P);
				if (Panel->IsTable())
				{
					Table(P);
				}
				else if (Panel->IsClear())
				{
					if (Range->GetView() != EGolfView::Ball)
					{
						Marks(P);
					}
					if (Range->GetGame().bOn)
					{
						Board(P);
					}
				}
				return P.Layer;
			}
			return Layer;
		}

	private:
		struct FPen
		{
			const FGeometry& G;
			FSlateWindowElementList& Out;
			int32 Layer;

			void Box(float X, float Y, float BoxW, float BoxH, const FLinearColor& C, const FSlateBrush* Brush = Round())
			{
				FSlateDrawElement::MakeBox(Out, ++Layer, G.ToPaintGeometry(FVector2f(BoxW, BoxH), FSlateLayoutTransform(FVector2f(X, Y))), Brush, ESlateDrawEffect::None, C);
			}

			void Line(TArray<FVector2f> Points, const FLinearColor& C, float Thick)
			{
				FSlateDrawElement::MakeLines(Out, ++Layer, G.ToPaintGeometry(), MoveTemp(Points), ESlateDrawEffect::None, C, true, Thick);
			}

			/** Measured at the size it is drawn, so that centred text is centred. */
			float Wide(const FString& S, const FSlateFontInfo& F) const
			{
				return FSlateApplication::Get().GetRenderer()->GetFontMeasureService()->Measure(S, F, G.Scale).X / G.Scale;
			}

			/** Align: 0 left, 0.5 centre, 1 right of X. Y is the baseline. Returns the width. */
			float Text(float X, float Y, const FString& S, const FSlateFontInfo& F, const FLinearColor& C, float Align = 0.0f)
			{
				const TSharedRef<FSlateFontMeasure> M = FSlateApplication::Get().GetRenderer()->GetFontMeasureService();
				const float Width = Wide(S, F);
				const float Top = Y - (M->GetMaxCharacterHeight(F, G.Scale) + M->GetBaseline(F, G.Scale)) / G.Scale;
				FSlateDrawElement::MakeText(Out, ++Layer, G.ToPaintGeometry(FVector2f(Width + 4, 120), FSlateLayoutTransform(FVector2f(X - Width * Align, Top))), S, F, ESlateDrawEffect::None, C);
				return Width;
			}

			/** Large figure with a small grey unit behind it. */
			void Figure(float X, float Y, const FString& S, const FString& Unit, float Px, const FLinearColor& C, float Align)
			{
				const FSlateFontInfo Big = Font(EFace::Narrow, Px), Small = Font(EFace::Bold, Px * 0.5f);
				const float Space = Px * 0.16f, Start = X - (Wide(S, Big) + Space + Wide(Unit, Small)) * Align;
				const float Past = Text(Start, Y, S, Big, C);
				Text(Start + Past + Space, Y, Unit, Small, Hex(Grey));
			}
		};

		void Head(FPen& P) const
		{
			P.Box(-10, BarY, 490, BarH, Hex(0x23282F, 0.88f));
			P.Text(Edge, BarY + 34, TEXT("GCFIVE"), Font(EFace::Narrow, 25), FLinearColor::White);
			P.Text(Edge + 100, BarY + 32, Range->GetGame().bOn ? TEXT("CLOSEST TO THE PIN") : TEXT("RANGE PRACTICE"), Font(EFace::Narrow, 19), Hex(Grey));
		}

		/** Club badge at the lower left. The button over it opens the shot setup. */
		void Club(FPen& P) const
		{
			const FGolfShotResult& R = Range->GetShot();
			const FGolfForm& F = Range->IsWaiting() ? Range->Form : Range->GetFlown();
			P.Box(Edge + 40, FootY - 6, TilesW - 40, 52, Hex(Back, 0.85f));
			P.Box(Edge, FootY - 22, 78, 78, Hex(Sheeted), Disc());
			P.Text(Edge + 39, FootY + 29, F.Code, Font(EFace::Narrow, 32), FLinearColor::White, 0.5f);
			P.Text(Edge + 92, FootY + 18, F.Label.ToUpper(), Font(EFace::Narrow, 20), FLinearColor::White);
			P.Text(Edge + 92, FootY + 37, !Range->IsWaiting() && Range->Time >= R.HangTimeS ? FGolfForm::Shape(R.CurveM) : FString(TEXT("Change club")), Font(EFace::Text, 14), Hex(Grey));
		}

		void Tiles(FPen& P) const
		{
			const TArray<FString>& Ids = Panel->GetTiles();
			for (int32 i = 0; i < SGolfPanel::MaxTiles; ++i)
			{
				const float X = Edge + (i % 2) * (TileW + Gap), Y = TilesY + (i / 2) * (TileH + Gap), Mid = X + TileW / 2;
				const FGolfMetric* M = Ids.IsValidIndex(i) ? GolfMetrics::Find(Ids[i]) : nullptr;
				if (!M)
				{
					// Free places only show while choosing.
					if (Panel->IsPick())
					{
						P.Box(X, Y, TileW, TileH, Hex(Back, 0.45f));
					}
					continue;
				}
				P.Box(X, Y, TileW, TileH, Hex(Back, 0.97f));
				const FString Name = FString(M->Name).ToUpper(), Shown = Live(*M, *Range);
				P.Text(Mid, Y + 27, Name, Font(EFace::Narrow, 17), Hex(Accent), 0.5f);
				P.Text(Mid, Y + 69, Shown, Font(EFace::Narrow, 37), FLinearColor::White, 0.5f);
				P.Text(Mid, Y + 93, M->Unit, Font(EFace::Bold, 15), Hex(Grey), 0.5f);
			}
		}

		bool Project(const FVector& World, FVector2f& At) const
		{
			const APlayerController* Player = Range->GetWorld()->GetFirstPlayerController();
			FVector2D Px;
			int32 VW = 0, VH = 0;
			if (!Player || !Player->ProjectWorldLocationToScreen(World, Px, true))
			{
				return false;
			}
			Player->GetViewportSize(VW, VH);
			if (VW <= 0 || VH <= 0)
			{
				return false;
			}
			const float S = FMath::Min(VW / W, VH / H);
			At = FVector2f((Px.X - (VW - S * W) / 2) / S, (Px.Y - (VH - S * H) / 2) / S);
			return At.X > Edge + TilesW + 40 && At.X < ShotsX - 40 && At.Y > 60 && At.Y < 780;
		}

		/** Small labels on the trace: top and landing. */
		void Marks(FPen& P) const
		{
			const FGolfShotResult& R = Range->GetShot();
			const auto Mark = [&](double When, float DY, const FString& S, const TCHAR* Unit)
			{
				FVector2f At;
				if (Range->Time < When || !Project(Range->Drawn(When), At))
				{
					return;
				}
				const float BoxW = P.Wide(S, Font(EFace::Narrow, 21)) + 42, X = FMath::Clamp(At.X - BoxW / 2, Edge + TilesW + 10, ShotsX - 10 - BoxW), Y = At.Y + DY;
				P.Line({At, FVector2f(At.X, DY < 0 ? Y + 34 : Y)}, FLinearColor(1, 1, 1, 0.8f), 1.5f);
				Sign(P, X, Y, BoxW, S, Unit);
			};
			Mark(R.ApexTimeS, -66, GolfMetrics::Number(R.ApexM * Ft, 0), TEXT("ft"));
			Mark(R.HangTimeS, 34, GolfMetrics::Number(R.CarryM * Yd, 0), TEXT("yd"));
		}

		/** White distance sign, as on the target. */
		static void Sign(FPen& P, float X, float Y, float BoxW, const FString& S, const TCHAR* Unit)
		{
			P.Box(X, Y, BoxW, 34, FLinearColor::White);
			const float Past = P.Text(X + 10, Y + 25, S, Font(EFace::Narrow, 21), Hex(Back));
			P.Text(X + 14 + Past, Y + 25, Unit, Font(EFace::Bold, 13), Hex(0x6A6A6A));
		}

		/** Score of the game at the top. */
		void Board(FPen& P) const
		{
			const FGolfGame& Game = Range->GetGame();
			const FGolfOutcome& O = Range->GetOutcome();
			const FGolfForm& F = Range->Form;
			const TCHAR* Pins[] = {TEXT("FRONT"), TEXT("MIDDLE"), TEXT("BACK")};
			const FVector2D Pin = Game.PinM();
			const FString ToPin = GolfMetrics::Number(Pin.Size() * Yd, 0);
			// The flag to aim at, as there are several on the range.
			FVector2f Top;
			if (Range->GetView() != EGolfView::Ball && Project(FVector(Pin.X, Pin.Y, FRangeLayout::Get().Height(Pin.X, Pin.Y) + 2.4) * 100.0, Top))
			{
				const float TagW = P.Wide(ToPin, Font(EFace::Narrow, 21)) + 42;
				P.Line({Top, FVector2f(Top.X, Top.Y - 22)}, FLinearColor::White, 2);
				Sign(P, Top.X - TagW / 2, Top.Y - 56, TagW, ToPin, TEXT("yd"));
			}
			constexpr float BoxW = 480, X = 540, Mid = X + BoxW / 2, Part = BoxW / 3;
			P.Box(X, BarY, BoxW, 124, Hex(0x23282F, 0.88f));
			P.Figure(X + Part * 0.5f, 60, ToPin, TEXT("yd"), 27, FLinearColor::White, 0.5f);
			P.Figure(X + Part * 1.5f, 60, Pins[Game.Pin], TEXT("pin"), 27, FLinearColor::White, 0.5f);
			P.Figure(X + Part * 2.5f, 60, FString::Printf(TEXT("%.0f'%.0f\""), F.GreenFeet, F.GreenInches), TEXT("stimp"), 27, FLinearColor::White, 0.5f);
			for (const float At : {X + Part, X + 2 * Part})
			{
				P.Line({FVector2f(At, 38), FVector2f(At, 60)}, Hex(0x6A6A6A), 1);
			}
			const TArray<double> Misses = Range->GetMisses();
			const bool bMine = !Range->IsWaiting() && O.TargetYards == Game.Yards();
			const FSlateFontInfo Big = Font(EFace::Narrow, 34);
			if (bMine && Range->Time >= Range->GetShot().RestTimeS - 0.01)
			{
				P.Text(Mid, 107, O.bHoled ? FString(TEXT("IN THE HOLE")) : GolfGame::FeetInches(O.MissM).ToUpper() + TEXT(" FROM PIN"), Big, Hex(Accent), 0.5f);
			}
			else
			{
				P.Text(Mid, 107, bMine ? TEXT("IN PLAY") : TEXT("READY"), Big, FLinearColor::White, 0.5f);
			}
			P.Text(Mid, 135, Misses.IsEmpty()
				? FString(bMine ? TEXT("First shot at this pin") : TEXT("Press Enter to hit"))
				: FString::Printf(TEXT("Shots %d     Closest %s     Average %s"), Misses.Num(), *GolfGame::FeetInches(FMath::Min(Misses)), *GolfGame::FeetInches(GolfMetrics::Spread(Misses).Mean)),
				Font(EFace::Bold, 14), Hex(0xC8C8C8), 0.5f);
		}

		void Table(FPen& P) const
		{
			const FGolfShotResult& R = Range->GetShot();
			const FGolfForm& F = Range->GetFlown();
			const TCHAR* Surfaces[] = {TEXT("Green"), TEXT("Fairway"), TEXT("Tee"), TEXT("Light rough"), TEXT("Rough"), TEXT("Bunker"), TEXT("Cart path")};
			P.Box(PaneX, TilesY, PaneW, 690, Hex(Sheeted, 0.97f));
			constexpr float ColumnStep = 233, RowH = 46;
			float X = PaneX + 26 - ColumnStep, Y = 0;
			const TCHAR* Group = TEXT("");
			const auto Entry = [&](const FString& Name, const FString& V, const TCHAR* Unit, const FString& Below)
			{
				Y += RowH;
				P.Line({FVector2f(X, Y - 30), FVector2f(X + 208, Y - 30)}, Hex(Raised), 1);
				P.Text(X, Y - 3, Name, Font(EFace::Bold, 14), Hex(0xD0D0D0));
				P.Text(X + 172, Y - 3, V, Font(EFace::Narrow, 21), FLinearColor::White, 1.0f);
				P.Text(X + 177, Y - 3, Unit, Font(EFace::Text, 12), Hex(Grey));
				P.Text(X + 172, Y + 11, Below, Font(EFace::Text, 11), Hex(Grey), 1.0f);
			};
			for (const FGolfMetric& M : GolfMetrics::All())
			{
				if (FCString::Strcmp(Group, M.Group) != 0)
				{
					Group = M.Group;
					X += ColumnStep;
					Y = TilesY + 46;
					P.Text(X, Y - 6, FString(Group).ToUpper(), Font(EFace::Narrow, 25), FLinearColor::White);
				}
				// Spread over this session's shots with the same club.
				TArray<double> Same;
				for (const FGolfRecord& Record : Range->GetRecords())
				{
					if (Record.Form.Label == F.Label)
					{
						Same.Add(M.Get(Record.Form, Record.Shot));
					}
				}
				const FGolfSpread S = GolfMetrics::Spread(Same);
				Entry(M.Name, M.Show(M.Get(F, R)), M.Unit, S.Count > 1 ? FString::Printf(TEXT("avg %s  \u00B1%s"), *M.Show(S.Mean), *GolfMetrics::Number(S.Deviation, M.Digits)) : FString());
				if (FCString::Strcmp(M.Id, TEXT("rest_time")) == 0)
				{
					Entry(TEXT("Landed On"), Surfaces[FMath::Clamp(Range->GetSurface(), 0, 6)], TEXT(""), FString());
				}
			}
			const float NoteX = PaneX + 26;
			P.Text(NoteX, 732, TEXT("Club numbers are estimated from the ball alone and assume a centred strike. They are not measured."), Font(EFace::Text, 14), Hex(Grey));
			P.Text(NoteX, 756, R.Warnings == 0 ? FString(TEXT("The whole flight is inside the measured range of the ball model.")) : TEXT("Part of this flight is extrapolated beyond the measured range: ") + Reasons(R.Warnings) + TEXT("."),
				Font(EFace::Text, 14), Hex(R.Warnings ? Amber : Grey));
		}

		static FString Reasons(uint32 Bits)
		{
			const TCHAR* Names[] = {TEXT("ball speed too low"), TEXT("ball speed too high"), TEXT("spin too high for the speed"), TEXT("spin too low for the speed"), TEXT("reverse lift possible")};
			TArray<FString> Parts;
			for (int32 i = 0; i < UE_ARRAY_COUNT(Names); ++i)
			{
				if (Bits & (1u << i))
				{
					Parts.Add(Names[i]);
				}
			}
			return FString::Join(Parts, TEXT(", "));
		}

		TWeakObjectPtr<AGolfShotActor> Range;
		const SGolfPanel* Panel = nullptr;
	};

	const FButtonStyle& Bare()
	{
		static const FButtonStyle Style = FButtonStyle()
			.SetNormal(FSlateNoResource()).SetHovered(FSlateNoResource()).SetPressed(FSlateNoResource()).SetDisabled(FSlateNoResource())
			.SetNormalPadding(0).SetPressedPadding(0);
		return Style;
	}

	const FSliderStyle& Track()
	{
		static const FSlateColorBrush Bar(FLinearColor::White);
		static const FSliderStyle Style = []
		{
			FSlateRoundedBoxBrush Thumb(FLinearColor::White, 7.0f, FVector2f(14, 14));
			return FSliderStyle()
				.SetNormalBarImage(Bar).SetHoveredBarImage(Bar).SetDisabledBarImage(Bar)
				.SetNormalThumbImage(Thumb).SetHoveredThumbImage(Thumb).SetDisabledThumbImage(Thumb)
				.SetBarThickness(3);
		}();
		return Style;
	}

	enum class ELook { Segment, Option, Dark, Primary, Circle };

	const FSlateBrush* Skin(ELook Look, bool bOn)
	{
		static const FSlateRoundedBoxBrush White(FLinearColor::White, 5.0f), Clear(FLinearColor::Transparent, 5.0f), Dark(Hex(0x272727, 0.96f), 6.0f), Orange(Hex(Accent), 5.0f),
			Idle(Hex(0x1C1C1C), 5.0f, Hex(0x6E6E6E), 1.0f), Chosen(Hex(Burnt), 5.0f, Hex(Accent), 1.5f), Ring(Hex(0x1C1C1C), 23.0f, Hex(0xA0A0A0), 1.5f);
		switch (Look)
		{
		case ELook::Segment: return bOn ? &White : &Clear;
		case ELook::Option: return bOn ? &Chosen : &Idle;
		case ELook::Dark: return bOn ? &Chosen : &Dark;
		case ELook::Circle: return &Ring;
		default: return &Orange;
		}
	}

	/** Buttons never take the keyboard, so the range keys keep working. */
	TSharedRef<SWidget> Wrap(ELook Look, TAttribute<bool> On, TFunction<void()> Click, FMargin Pad, EHorizontalAlignment Align, TSharedRef<SWidget> Inside)
	{
		const TSharedRef<SButton> Button = SNew(SButton)
			.ButtonStyle(&Bare())
			.IsFocusable(false)
			.ContentPadding(0)
			.OnClicked_Lambda([Click] { Click(); return FReply::Handled(); });
		const TWeakPtr<SButton> Weak = Button;
		Button->SetContent(SNew(SBorder).Padding(Pad).VAlign(VAlign_Center).HAlign(Align)
			.BorderImage_Lambda([Look, On] { return Skin(Look, On.Get()); })
			.ColorAndOpacity_Lambda([Weak] { const TSharedPtr<SButton> B = Weak.Pin(); return B && B->IsHovered() ? FLinearColor(1, 1, 1, 0.75f) : FLinearColor::White; })
			[Inside]);
		return Button;
	}

	TSharedRef<SWidget> Button(TAttribute<FText> Text, ELook Look, TAttribute<bool> On, TFunction<void()> Click, float Pad = 14.0f, float Px = 16.0f, EFace Face = EFace::Narrow)
	{
		return Wrap(Look, On, Click, FMargin(Pad, 0), HAlign_Center,
			SNew(STextBlock).Text(Text).Font(Font(Face, Px)).ColorAndOpacity_Lambda([On, Look] { return FSlateColor(Look == ELook::Segment && On.Get() ? Hex(Back) : FLinearColor::White); }));
	}

	TSharedRef<SWidget> Sheet(TAttribute<EVisibility> Show, FMargin Pad, TSharedRef<SWidget> Inside)
	{
		return SNew(SBorder).Visibility(Show).BorderImage(Round()).BorderBackgroundColor(Hex(Sheeted, 0.98f)).Padding(Pad)[Inside];
	}

	TSharedRef<STextBlock> Say(const FString& S, EFace Face, float Px, const FLinearColor& C = FLinearColor::White)
	{
		return SNew(STextBlock).Text(FText::FromString(S)).Font(Font(Face, Px)).ColorAndOpacity(C);
	}

	const FSpinBoxStyle& Entry()
	{
		static const FSpinBoxStyle Style = []
		{
			const FSlateRoundedBoxBrush Idle(Hex(0x262626), 5.0f, Hex(0x555555), 1.0f), Hot(Hex(0x2E2E2E), 5.0f, Hex(Accent), 1.0f), Fill(Hex(0x3A3A3A), 5.0f);
			return FSpinBoxStyle()
				.SetBackgroundBrush(Idle).SetActiveBackgroundBrush(Hot).SetHoveredBackgroundBrush(Hot)
				.SetActiveFillBrush(Fill).SetHoveredFillBrush(Fill).SetInactiveFillBrush(Fill)
				.SetArrowsImage(FSlateNoResource()).SetForegroundColor(FLinearColor::White).SetTextPadding(FMargin(10, 0));
		}();
		return Style;
	}

	FText Words(const TCHAR* S) { return FText::FromString(S); }

	const TCHAR* ConfigSection = TEXT("GCFive.Panel");
}

void SGolfPanel::Construct(const FArguments& Args, AGolfShotActor* InRange)
{
	Range = InRange;
	TArray<FString> Saved;
	GConfig->GetArray(ConfigSection, TEXT("Tiles"), Saved, GGameUserSettingsIni);
	Saved.RemoveAll([](const FString& Id) { return !GolfMetrics::Find(Id); });
	Saved.SetNum(FMath::Min(Saved.Num(), MaxTiles));
	Tiles = Saved.IsEmpty() ? GolfMetrics::Defaults() : Saved;

	SetVisibility(EVisibility::SelfHitTestInvisible);
	const auto Corner = [](float X, float Y) { return FMargin(X, Y, 0, 0); };
	ChildSlot
	[
		SNew(SScaleBox).Stretch(EStretch::ScaleToFit).Visibility(EVisibility::SelfHitTestInvisible)
		[
			SNew(SBox).WidthOverride(W).HeightOverride(H).Visibility(EVisibility::SelfHitTestInvisible)
			[
				SNew(SOverlay).Visibility(EVisibility::SelfHitTestInvisible)
				+ SOverlay::Slot()
				[
					SNew(SGolfReadout, InRange, this)
				]
				+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(Corner(Edge, TilesY + 4 * (TileH + Gap) - 2))
				[
					SNew(SBox).WidthOverride(TilesW).HeightOverride(30)
					[
						Button(TAttribute<FText>::CreateLambda([this] { return Words(IsPick() ? TEXT("Done") : TEXT("Edit tiles")); }), ELook::Segment, false, [this] { TogglePick(); }, 14, 16, EFace::Bold)
					]
				]
				+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(Corner(Edge, FootY - 22))
				[
					SNew(SBox).WidthOverride(TilesW).HeightOverride(78)[Button(FText(), ELook::Segment, false, [this] { ToggleForm(); })]
				]
				+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(Corner(ShotsX, TilesY))
				[
					SNew(SBox).WidthOverride(ShotsW)
					.Visibility_Lambda([this] { return IsTable() || IsPick() ? EVisibility::Collapsed : EVisibility::SelfHitTestInvisible; })[History()]
				]
				+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(Corner(PaneX, FootY))
				[
					SNew(SBox).WidthOverride(PaneW).HeightOverride(FootH)[Controls()]
				]
				+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(Corner(PaneX, TilesY))
				[
					SNew(SBox).WidthOverride(470).Visibility(EVisibility::SelfHitTestInvisible)[Form()]
				]
				+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(Corner(PaneX, TilesY))
				[
					SNew(SBox).WidthOverride(PaneW).Visibility(EVisibility::SelfHitTestInvisible)[Pick()]
				]
				+ SOverlay::Slot().HAlign(HAlign_Left).VAlign(VAlign_Top).Padding(Corner(PaneX, TilesY))
				[
					SNew(SBox).WidthOverride(500).Visibility(EVisibility::SelfHitTestInvisible)[GamePane()]
				]
				+ SOverlay::Slot().HAlign(HAlign_Right).VAlign(VAlign_Top).Padding(0, BarY, Edge, 0)
				[
					SNew(SBox).HeightOverride(BarH)[Menu()]
				]
			]
		]
	];
}

void SGolfPanel::ToggleHidden()
{
	SetVisibility(GetVisibility() == EVisibility::Collapsed ? EVisibility::SelfHitTestInvisible : EVisibility::Collapsed);
}

void SGolfPanel::SetTiles(const TArray<FString>& Ids)
{
	Tiles = Ids;
	GConfig->SetArray(ConfigSection, TEXT("Tiles"), Tiles, GGameUserSettingsIni);
	GConfig->Flush(false, GGameUserSettingsIni);
}

void SGolfPanel::ToggleTile(const FString& Id)
{
	TArray<FString> Next = Tiles;
	if (Next.Remove(Id) == 0)
	{
		if (Next.Num() >= MaxTiles)
		{
			return;
		}
		Next.Add(Id);
	}
	SetTiles(Next);
}

FVector2f SGolfPanel::ToScreen(const FVector2f& At) const
{
	const FGeometry& G = GetTickSpaceGeometry();
	const FVector2f Size = G.GetLocalSize();
	const float S = FMath::Min(Size.X / W, Size.Y / H);
	return G.LocalToAbsolute((Size - FVector2f(W, H) * S) / 2 + At * S);
}

double SGolfPanel::End() const
{
	return Range.IsValid() && !Range->GetShot().Path.IsEmpty() ? Range->GetShot().Path.Last().Time : 1.0;
}

TSharedRef<SWidget> SGolfPanel::History()
{
	constexpr int32 Lines = 10;
	const TSharedRef<SVerticalBox> Box = SNew(SVerticalBox);
	Box->AddSlot().AutoHeight().Padding(14, 6, 14, 8)
	[
		SNew(SHorizontalBox)
		+ SHorizontalBox::Slot().FillWidth(1).VAlign(VAlign_Bottom)[Say(TEXT("SHOTS"), EFace::Narrow, 20)]
		+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Bottom)[Say(TEXT("CARRY"), EFace::Narrow, 15, Hex(Accent))]
		+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Bottom).Padding(4, 0, 0, 1)[Say(TEXT("yd"), EFace::Bold, 12, Hex(Grey))]
	];
	for (int32 i = 0; i < Lines; ++i)
	{
		// Newest on top.
		const auto Get = [this, i]() -> const FGolfRecord*
		{
			const TArray<FGolfRecord>* All = Range.IsValid() ? &Range->GetRecords() : nullptr;
			return All && All->IsValidIndex(All->Num() - 1 - i) ? &(*All)[All->Num() - 1 - i] : nullptr;
		};
		const auto On = [this, Get] { const FGolfRecord* R = Get(); return R && R->Number == Range->GetShown(); };
		const auto Cell = [Get, On](EFace Face, float Px, TFunction<FString(const FGolfRecord&)> Say, ETextJustify::Type Side, bool bSoft)
		{
			return SNew(STextBlock).Font(Font(Face, Px)).Justification(Side)
				.ColorAndOpacity_Lambda([On, bSoft] { return FSlateColor(bSoft && !On() ? Hex(Grey) : FLinearColor::White); })
				.Text_Lambda([Get, Say] { const FGolfRecord* R = Get(); return R ? FText::FromString(Say(*R)) : FText(); });
		};
		Box->AddSlot().AutoHeight()
		[
			SNew(SBox).HeightOverride(37).Padding(FMargin(6, 0, 6, 4))
			.Visibility_Lambda([Get] { return Get() ? EVisibility::Visible : EVisibility::Collapsed; })
			[
				Wrap(ELook::Option, TAttribute<bool>::CreateLambda(On),
					[this, Get] { if (const FGolfRecord* R = Get()) { Range->ShowRecord(R->Number); } }, FMargin(9, 0), HAlign_Fill,
					SNew(SHorizontalBox)
					+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
					[
						SNew(SBox).WidthOverride(26)[Cell(EFace::Narrow, 15, [](const FGolfRecord& R) { return FString::FromInt(R.Number); }, ETextJustify::Left, true)]
					]
					+ SHorizontalBox::Slot().FillWidth(1).VAlign(VAlign_Center)
					[
						Cell(EFace::Bold, 14, [](const FGolfRecord& R) { return R.Form.Label; }, ETextJustify::Left, false)
					]
					+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)
					[
						// The shot in the air keeps its result to itself until it lands.
						Cell(EFace::Narrow, 18, [this](const FGolfRecord& R)
						{
							const bool bFlying = R.Number == Range->GetRecords().Last().Number && R.Number == Range->GetShown() && Range->Time < R.Shot.HangTimeS;
							return bFlying ? FString(TEXT("---")) : GolfMetrics::Number(R.Shot.CarryM * Yd, 1);
						}, ETextJustify::Right, false)
					])
			]
		];
	}
	return SNew(SBorder).BorderImage(Round()).BorderBackgroundColor(Hex(Back, 0.94f)).Padding(0, 4)[Box];
}

TSharedRef<SWidget> SGolfPanel::Controls()
{
	const TCHAR* Views[] = {TEXT("TEE"), TEXT("FOLLOW"), TEXT("SIDE"), TEXT("LANDING"), TEXT("BALL"), TEXT("FREE")};
	const TSharedRef<SHorizontalBox> Bar = SNew(SHorizontalBox);
	for (int32 i = 0; i < UE_ARRAY_COUNT(Views); ++i)
	{
		const EGolfView V = static_cast<EGolfView>(i);
		Bar->AddSlot().AutoWidth()
		[
			Button(Words(Views[i]), ELook::Segment, TAttribute<bool>::CreateLambda([this, V] { return Range.IsValid() && Range->GetView() == V; }), [this, V] { if (Range.IsValid()) { Range->SetView(V); } })
		];
	}
	Bar->AddSlot().AutoWidth().Padding(18, 0, 0, 0)
	[
		SNew(SBox).WidthOverride(72)
		[
			Button(TAttribute<FText>::CreateLambda([this]
			{
				return Words(Range.IsValid() && Range->Time >= End() ? TEXT("REPLAY") : Range.IsValid() && Range->bPaused ? TEXT("PLAY") : TEXT("PAUSE"));
			}), ELook::Segment, false, [this]
			{
				if (Range.IsValid())
				{
					if (Range->Time >= End())
					{
						Range->Replay();
					}
					else
					{
						Range->bPaused = !Range->bPaused;
					}
				}
			}, 4)
		]
	];
	Bar->AddSlot().AutoWidth()
	[
		SNew(SBox).WidthOverride(72)
		[
			// Full, quarter, tenth and hundredth speed; the last one shows the spin.
			Button(TAttribute<FText>::CreateLambda([this] { return FText::FromString(FString::SanitizeFloat(Range.IsValid() ? Range->Speed : 1.0, 0) + TEXT("x")); }), ELook::Segment, false, [this]
			{
				if (Range.IsValid())
				{
					const double S = Range->Speed;
					Range->Speed = S > 0.9 ? 0.25 : S > 0.2 ? 0.1 : S > 0.05 ? 0.01 : 1.0;
				}
			}, 4)
		]
	];
	Bar->AddSlot().FillWidth(1).VAlign(VAlign_Center).Padding(12, 0)
	[
		SNew(SSlider)
		.Style(&Track())
		.IsFocusable(false)
		.Value_Lambda([this] { return Range.IsValid() ? float(Range->Time / End()) : 0.0f; })
		.SliderBarColor(Hex(0x6A6A6A))
		.SliderHandleColor(Hex(Accent))
		.OnValueChanged_Lambda([this](float V)
		{
			if (Range.IsValid())
			{
				Range->Time = V * End();
				Range->bPaused = true;
			}
		})
	];
	Bar->AddSlot().AutoWidth().VAlign(VAlign_Center).Padding(0, 0, 18, 0)
	[
		SNew(SBox).WidthOverride(60)
		[
			SNew(STextBlock).Font(Font(EFace::Bold, 14)).Justification(ETextJustify::Right).ColorAndOpacity(Hex(Grey))
			.Text_Lambda([this] { return FText::FromString(GolfMetrics::Number(Range.IsValid() ? Range->Time : 0.0, 1) + TEXT(" s")); })
		]
	];
	return SNew(SBorder).BorderImage(Round()).BorderBackgroundColor(Hex(Back, 0.94f)).Padding(4)[Bar];
}

TSharedRef<SWidget> SGolfPanel::Menu()
{
	const TSharedRef<SHorizontalBox> Bar = SNew(SHorizontalBox);
	const auto Switch = [this, &Bar](const TCHAR* Name, EGolfPane Which)
	{
		Bar->AddSlot().AutoWidth().Padding(8, 0, 0, 0)[Button(Words(Name), ELook::Dark, TAttribute<bool>::CreateLambda([this, Which] { return Pane == Which; }), [this, Which] { Toggle(Which); }, 20, 17)];
	};
	Switch(TEXT("CLOSEST TO PIN"), EGolfPane::Game);
	Switch(TEXT("ALL DATA"), EGolfPane::Table);
	Switch(TEXT("SHOT SETUP"), EGolfPane::Form);
	return Bar;
}

TSharedRef<SWidget> SGolfPanel::GamePane()
{
	const TSharedRef<SVerticalBox> Box = SNew(SVerticalBox);
	const auto Title = [&Box](const TCHAR* Name) { Box->AddSlot().AutoHeight().Padding(0, 18, 0, 8)[Say(Name, EFace::Bold, 17)]; };
	const auto Change = [this](TFunction<void(FGolfGame&)> Edit)
	{
		if (Range.IsValid())
		{
			FGolfGame G = Range->GetGame();
			Edit(G);
			Range->SetGame(G);
		}
	};
	/** One row of choices. */
	const auto Choices = [&Box](const TArray<FString>& Names, TFunction<bool(int32)> On, TFunction<void(int32)> Click)
	{
		const TSharedRef<SUniformGridPanel> Grid = SNew(SUniformGridPanel).SlotPadding(4);
		for (int32 i = 0; i < Names.Num(); ++i)
		{
			Grid->AddSlot(i, 0)[SNew(SBox).HeightOverride(42)[Button(FText::FromString(Names[i]), ELook::Option, TAttribute<bool>::CreateLambda([On, i] { return On(i); }), [Click, i] { Click(i); }, 2, 16, EFace::Bold)]];
		}
		Box->AddSlot().AutoHeight().Padding(-4, 0)[Grid];
	};
	Box->AddSlot().AutoHeight()[Say(TEXT("SETUP"), EFace::Narrow, 36)];
	Title(TEXT("Closest to the pin"));
	Choices({TEXT("Off"), TEXT("On")}, [this](int32 i) { return Range.IsValid() && Range->GetGame().bOn == (i == 1); }, [Change](int32 i) { Change([i](FGolfGame& G) { G.bOn = i == 1; }); });
	TArray<FString> Greens;
	for (const FRangeTarget& T : FRangeLayout::Get().Targets)
	{
		Greens.Add(FString::FromInt(T.Yards));
	}
	Title(TEXT("Distance, yd"));
	Choices(Greens, [this](int32 i) { return Range.IsValid() && Range->GetGame().Target == i; }, [Change](int32 i) { Change([i](FGolfGame& G) { G.Target = i; G.bOn = true; }); });
	Title(TEXT("Pin location"));
	Choices({TEXT("Front"), TEXT("Middle"), TEXT("Back")}, [this](int32 i) { return Range.IsValid() && Range->GetGame().Pin == i; }, [Change](int32 i) { Change([i](FGolfGame& G) { G.Pin = i; G.bOn = true; }); });

	Title(TEXT("Green speed, Stimpmeter"));
	// Inches carry over into feet.
	const auto Step = [this](int32 Inches)
	{
		if (Range.IsValid())
		{
			const int32 All = FMath::Clamp(FMath::RoundToInt32(Range->Form.GreenFeet * 12 + Range->Form.GreenInches) + Inches, 5 * 12, 15 * 12 + 11);
			Range->Form.GreenFeet = All / 12;
			Range->Form.GreenInches = All % 12;
		}
	};
	const auto Stepper = [this, Step](double FGolfForm::* Value, int32 Inches, const TCHAR* Unit)
	{
		const auto Knob = [Step](const TCHAR* Sign, int32 By) { return SNew(SBox).WidthOverride(46).HeightOverride(46)[Button(Words(Sign), ELook::Circle, false, [Step, By] { Step(By); }, 0, 26, EFace::Bold)]; };
		return SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)[Knob(TEXT("-"), -Inches)]
			+ SHorizontalBox::Slot().FillWidth(1)
			[
				SNew(SVerticalBox)
				+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center)
				[
					SNew(STextBlock).Font(Font(EFace::Narrow, 36)).ColorAndOpacity(FLinearColor::White)
					.Text_Lambda([this, Value] { return FText::AsNumber(Range.IsValid() ? FMath::RoundToInt32(Range->Form.*Value) : 0); })
				]
				+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center)[Say(Unit, EFace::Bold, 14, Hex(Grey))]
			]
			+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center)[Knob(TEXT("+"), Inches)];
	};
	Box->AddSlot().AutoHeight()
	[
		SNew(SBorder).BorderImage(Round()).BorderBackgroundColor(Hex(0x242424)).Padding(FMargin(18, 10))
		[
			SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().FillWidth(1).Padding(0, 0, 20, 0)[Stepper(&FGolfForm::GreenFeet, 12, TEXT("ft"))]
			+ SHorizontalBox::Slot().FillWidth(1).Padding(20, 0, 0, 0)[Stepper(&FGolfForm::GreenInches, 1, TEXT("in"))]
		]
	];
	Box->AddSlot().AutoHeight().Padding(0, 14, 0, 0)[SNullWidget::NullWidget];
	Row(*Box, TEXT("Ground firmness, 0 soft to 1 hard"), &FGolfForm::Firmness, 0, 1, 0.01, TEXT(""));
	Box->AddSlot().AutoHeight().Padding(0, 8, 0, 0)
	[
		SNew(STextBlock).Font(Font(EFace::Text, 14)).AutoWrapText(true).ColorAndOpacity(Hex(Grey))
		.Text(Words(TEXT("Green speed sets how far the ball rolls once it lands on a green. Firmness sets the bounce.")))
	];
	Box->AddSlot().AutoHeight().Padding(0, 20, 0, 0)
	[
		SNew(SHorizontalBox)
		+ SHorizontalBox::Slot().AutoWidth().Padding(0, 0, 10, 0)[SNew(SBox).HeightOverride(48)[Button(Words(TEXT("RESET SCORE")), ELook::Option, false, [this] { if (Range.IsValid()) { Range->ClearMisses(); } }, 22, 17)]]
		+ SHorizontalBox::Slot().FillWidth(1)[SNew(SBox).HeightOverride(48)[Button(Words(TEXT("HIT SHOT")), ELook::Primary, false, [this] { if (Range.IsValid()) { Pane = EGolfPane::None; Range->HitForm(); } }, 13, 19)]]
	];
	return Sheet(TAttribute<EVisibility>::CreateLambda([this] { return Pane == EGolfPane::Game ? EVisibility::Visible : EVisibility::Collapsed; }), FMargin(28, 16, 28, 24), Box);
}

TSharedRef<SWidget> SGolfPanel::Pick()
{
	const TSharedRef<SHorizontalBox> Groups = SNew(SHorizontalBox);
	TSharedPtr<SUniformGridPanel> Grid;
	const TCHAR* Group = TEXT("");
	int32 Place = 0, Columns = 1;
	for (const FGolfMetric& M : GolfMetrics::All())
	{
		if (FCString::Strcmp(Group, M.Group) != 0)
		{
			Group = M.Group;
			Place = 0;
			const int32 Count = GolfMetrics::All().FilterByPredicate([Group](const FGolfMetric& Other) { return FCString::Strcmp(Other.Group, Group) == 0; }).Num();
			Columns = FMath::DivideAndRoundUp(Count, 4);
			Groups->AddSlot().AutoWidth().Padding(0, 0, 18, 0)
			[
				SNew(SVerticalBox)
				+ SVerticalBox::Slot().AutoHeight().Padding(4, 0, 0, 8)[Say(FString(Group).ToUpper(), EFace::Narrow, 28)]
				+ SVerticalBox::Slot().AutoHeight()[SAssignNew(Grid, SUniformGridPanel).SlotPadding(4)]
			];
		}
		const FString Id = M.Id;
		const FGolfMetric* Metric = &M;
		Grid->AddSlot(Place % Columns, Place / Columns)
		[
			SNew(SBox).WidthOverride(112).HeightOverride(90)
			[
				Wrap(ELook::Dark, TAttribute<bool>::CreateLambda([this, Id] { return Tiles.Contains(Id); }), [this, Id] { ToggleTile(Id); }, FMargin(2, 0), HAlign_Center,
					SNew(SVerticalBox)
					+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center)[Say(FString(M.Name).ToUpper(), EFace::Narrow, 14, Hex(Accent))]
					+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center)
					[
						SNew(STextBlock).Font(Font(EFace::Narrow, 23)).ColorAndOpacity(FLinearColor::White)
						.Text_Lambda([this, Metric] { return Range.IsValid() && !Range->GetShot().Path.IsEmpty() ? FText::FromString(Live(*Metric, *Range)) : FText(); })
					]
					+ SVerticalBox::Slot().AutoHeight().HAlign(HAlign_Center)[Say(M.Unit, EFace::Bold, 12, Hex(Grey))])
			]
		];
		++Place;
	}
	return Sheet(TAttribute<EVisibility>::CreateLambda([this] { return IsPick() ? EVisibility::Visible : EVisibility::Collapsed; }), FMargin(22, 18, 4, 20),
		SNew(SVerticalBox)
		+ SVerticalBox::Slot().AutoHeight().Padding(4, 0, 22, 18)
		[
			SNew(SHorizontalBox)
			+ SHorizontalBox::Slot().FillWidth(1).VAlign(VAlign_Center)
			[
				SNew(STextBlock).Font(Font(EFace::Bold, 17)).ColorAndOpacity(FLinearColor::White)
				.Text_Lambda([this]
				{
					return FText::FromString(Tiles.Num() >= MaxTiles
						? FString::Printf(TEXT("All %d tiles are in use. Click an outlined one to remove it."), MaxTiles)
						: FString::Printf(TEXT("%d of %d tiles in use. Click one to add it."), Tiles.Num(), MaxTiles));
				})
			]
			+ SHorizontalBox::Slot().AutoWidth()[SNew(SBox).HeightOverride(40)[Button(Words(TEXT("RESET")), ELook::Option, false, [this] { SetTiles(GolfMetrics::Defaults()); }, 22, 16)]]
			+ SHorizontalBox::Slot().AutoWidth().Padding(10, 0, 0, 0)[SNew(SBox).HeightOverride(40)[Button(Words(TEXT("DONE")), ELook::Primary, false, [this] { TogglePick(); }, 30, 16)]]
		]
		+ SVerticalBox::Slot().AutoHeight()[Groups]
		+ SVerticalBox::Slot().AutoHeight().Padding(4, 14, 0, 0)
		[
			Say(TEXT("Club numbers are estimated from the ball alone and assume a centred strike. They are not measured."), EFace::Text, 14, Hex(Grey))
		]);
}

void SGolfPanel::Row(SVerticalBox& Box, const TCHAR* Name, double FGolfForm::* Value, double Min, double Max, double Step, const TCHAR* Unit)
{
	const int32 Digits = Step >= 1.0 ? 0 : Step >= 0.1 ? 1 : 2;
	Box.AddSlot().AutoHeight().Padding(0, 1.5f)
	[
		SNew(SHorizontalBox)
		+ SHorizontalBox::Slot().FillWidth(1).VAlign(VAlign_Center)
		[
			SNew(STextBlock).Text(Words(Name)).Font(Font(EFace::Bold, 15)).ColorAndOpacity(Hex(0xD0D0D0))
		]
		+ SHorizontalBox::Slot().AutoWidth()
		[
			SNew(SBox).WidthOverride(130).HeightOverride(30)
			[
				SNew(SSpinBox<double>)
				.Style(&Entry())
				.Font(Font(EFace::Narrow, 17))
				.MinValue(Min).MaxValue(Max).MinSliderValue(Min).MaxSliderValue(Max)
				.Delta(Step)
				.MinFractionalDigits(Digits).MaxFractionalDigits(Digits)
				.ClearKeyboardFocusOnCommit(true)
				.Value_Lambda([this, Value] { return Range.IsValid() ? Range->Form.*Value : 0.0; })
				.OnValueChanged_Lambda([this, Value](double V) { if (Range.IsValid()) { Range->Form.*Value = V; } })
				.OnValueCommitted_Lambda([this, Value](double V, ETextCommit::Type)
				{
					if (Range.IsValid())
					{
						Range->Form.*Value = V;
					}
					FSlateApplication::Get().SetAllUserFocusToGameViewport();
				})
			]
		]
		+ SHorizontalBox::Slot().AutoWidth().VAlign(VAlign_Center).Padding(8, 0, 0, 0)
		[
			SNew(SBox).WidthOverride(46)[SNew(STextBlock).Text(Words(Unit)).Font(Font(EFace::Text, 14)).ColorAndOpacity(Hex(Grey))]
		]
	];
}

TSharedRef<SWidget> SGolfPanel::Form()
{
	const TSharedRef<SUniformGridPanel> Clubs = SNew(SUniformGridPanel).SlotPadding(3);
	const TArray<FGolfForm>& Presets = FGolfForm::Presets();
	for (int32 i = 0; i < Presets.Num(); ++i)
	{
		Clubs->AddSlot(i % 3, i / 3)
		[
			SNew(SBox).HeightOverride(38)
			[
				Button(FText::FromString(Presets[i].Label), ELook::Option, TAttribute<bool>::CreateLambda([this, i] { return Range.IsValid() && Range->Form.Label == FGolfForm::Presets()[i].Label; }),
					[this, i] { if (Range.IsValid()) { Range->Form.TakeLaunch(FGolfForm::Presets()[i]); } }, 4, 14, EFace::Bold)
			]
		];
	}
	const TSharedRef<SVerticalBox> Box = SNew(SVerticalBox);
	Box->AddSlot().AutoHeight().Padding(0, 0, 0, 12)[Say(TEXT("SHOT SETUP"), EFace::Narrow, 32)];
	Box->AddSlot().AutoHeight().Padding(-3, 0, -3, 6)[Clubs];
	Row(*Box, TEXT("Ball speed"), &FGolfForm::BallSpeedMph, 20, 215, 0.1, TEXT("mph"));
	Row(*Box, TEXT("Launch angle"), &FGolfForm::LaunchDeg, 0, 55, 0.1, TEXT("deg"));
	Row(*Box, TEXT("Launch direction, right +"), &FGolfForm::DirectionDeg, -20, 20, 0.1, TEXT("deg"));
	Row(*Box, TEXT("Spin rate"), &FGolfForm::TotalSpinRpm, 0, 13000, 1, TEXT("rpm"));
	Row(*Box, TEXT("Spin axis, right +"), &FGolfForm::SpinAxisDeg, -60, 60, 0.1, TEXT("deg"));
	Box->AddSlot().AutoHeight().Padding(0, 14, 0, 6)[Say(TEXT("Conditions"), EFace::Bold, 17)];
	Row(*Box, TEXT("Temperature"), &FGolfForm::TemperatureC, -10, 45, 0.1, TEXT("°C"));
	Row(*Box, TEXT("Humidity"), &FGolfForm::HumidityPct, 0, 100, 1, TEXT("%"));
	Row(*Box, TEXT("Altitude"), &FGolfForm::AltitudeM, 0, 3000, 1, TEXT("m"));
	Row(*Box, TEXT("Wind speed"), &FGolfForm::WindMps, 0, 20, 0.1, TEXT("m/s"));
	Row(*Box, TEXT("Wind from, 0 is headwind"), &FGolfForm::WindFromDeg, 0, 360, 1, TEXT("deg"));
	Row(*Box, TEXT("Ground firmness, 0 to 1"), &FGolfForm::Firmness, 0, 1, 0.01, TEXT(""));
	Row(*Box, TEXT("Ground moisture, 0 to 1"), &FGolfForm::Moisture, 0, 1, 0.01, TEXT(""));
	Box->AddSlot().AutoHeight().Padding(0, 8, 0, 0)
	[
		SNew(STextBlock).Font(Font(EFace::Text, 14)).AutoWrapText(true).ColorAndOpacity(Hex(0xFF8A70))
		.Visibility_Lambda([this] { return Range.IsValid() && !Range->Problem.IsEmpty() ? EVisibility::HitTestInvisible : EVisibility::Collapsed; })
		.Text_Lambda([this] { return FText::FromString(Range.IsValid() ? TEXT("Cannot simulate: ") + Range->Problem : FString()); })
	];
	Box->AddSlot().AutoHeight().Padding(0, 14, 0, 0)
	[
		SNew(SBox).HeightOverride(46)[Button(Words(TEXT("HIT SHOT")), ELook::Primary, false, [this] { if (Range.IsValid()) { Range->HitForm(); } }, 13, 19)]
	];
	return Sheet(TAttribute<EVisibility>::CreateLambda([this] { return IsForm() ? EVisibility::Visible : EVisibility::Collapsed; }), FMargin(24, 18), Box);
}
