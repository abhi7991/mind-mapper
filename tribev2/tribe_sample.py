import os
from dotenv import load_dotenv

load_dotenv()  # loads HF_TOKEN (and any other vars) from .env

from tribev2.demo_utils import TribeModel, download_file
from tribev2.plotting import PlotBrain
from tribev2.roi_analysis import (
    extract_roi_timeseries,
    cognitive_label_row,
    rank_regions,
    plot_region_ranking,
    print_region_summary,
)
from pathlib import Path

CACHE_FOLDER = Path("./cache")

if __name__ == "__main__":
    model = TribeModel.from_pretrained(
        "facebook/tribev2",
        cache_folder=CACHE_FOLDER,
    )

    plotter = PlotBrain(mesh="fsaverage5")

    text = """
Hello darkness, my old friend
I've come to talk with you again
Because a vision softly creeping
Left its seeds while I was sleeping
And the vision that was planted in my brain
Still remains
Within the sound of silence
In restless dreams I walked alone
Narrow streets of cobblestone
'Neath the halo of a street lamp
I turned my collar to the cold and damp
When my eyes were stabbed by the flash of a neon light
That split the night
And touched the sound of silence

"""
    text_type = "song"
    text_path = CACHE_FOLDER / f"{text_type}.txt"
    text_path.write_text(text)

    df = model.get_events_dataframe(text_path=text_path)
    print(df.head(8)[["type", "start", "duration", "filepath", "text", "context"]])

    preds, segments = model.predict(events=df)
    print(f"Predictions shape: {preds.shape}  (n_timesteps, n_vertices)")

    # ── ROI analysis ──────────────────────────────────────────────────────────

    # 1. Rank all 360 regions by mean activation, print summary table
    ranking = rank_regions(preds, model, top_n=30)
    print_region_summary(ranking, top_n=20)

    # 2. Save ranked table to CSV
    ranking.to_csv(CACHE_FOLDER / "region_ranking.csv")
    print(f"Region ranking saved → {CACHE_FOLDER / 'region_ranking.csv'}")

    # 3. Bar chart of top regions coloured by cognitive group
    fig_rank = plot_region_ranking(
        ranking,
        title=f"{text_type} — most active brain regions",
        save_path=str(CACHE_FOLDER / "region_ranking.png"),
    )

    # 4. Full timeseries per region, saved with cognitive labels
    roi_df = extract_roi_timeseries(preds, model)
    tagged = cognitive_label_row(roi_df)
    tagged.to_csv(CACHE_FOLDER / "roi_timeseries.csv")
    print(f"Full ROI timeseries saved → {CACHE_FOLDER / 'roi_timeseries.csv'}")

    # ── Brain surface visualisation ───────────────────────────────────────────
    n_timesteps = 15
    fig = plotter.plot_timesteps(
        preds[:n_timesteps],
        segments=segments[:n_timesteps],
        cmap="fire",
        norm_percentile=99,
        vmin=0.6,
        alpha_cmap=(0, 0.2),
        show_stimuli=True,
    )
    fig.savefig(CACHE_FOLDER / f"{text_type}_brain.png", dpi=200, bbox_inches="tight")
    print(f"Brain surface plot saved -> {CACHE_FOLDER / f'{text_type}_brain.png'}")
