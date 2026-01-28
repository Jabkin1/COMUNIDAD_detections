import uuid
import yaml
import rasterio
from tqdm import tqdm

from tiler import generate_tiles
from inference import YoloInference
from postprocess import postprocess
from geo import pixel_bbox_to_geo
from db import init_db, insert_detection

COMMIT_INTERVAL = 50

def main():
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    run_id = str(uuid.uuid4())

    inference = YoloInference(
        cfg["model"]["weights"],
        cfg["model"]["device"]
    )

    Session = init_db(cfg["database"]["url"])
    session = Session()

    geotiff_path = "data/input.tif"

    commit_counter = 0

    with rasterio.open(geotiff_path) as dataset:
        assert dataset.crs.to_epsg() == 4326, "Input CRS must be EPSG:4326"

        for window, row, col in tqdm(generate_tiles(dataset, cfg["tiling"]["tile_size"])):
            tile = dataset.read(window=window)
            transform = dataset.window_transform(window)

            tile_h, tile_w = tile.shape[1], tile.shape[2]

            raw_preds = inference.run(tile)[0]

            detections = postprocess(
                raw_preds,
                cfg["model"]["conf_threshold"],
                cfg["filters"]["min_object_size_px"],
                tile_w,
                tile_h
            )

            tile_id = f"{row}_{col}"

            for bbox, conf in detections:
                polygon = pixel_bbox_to_geo(bbox.tolist(), transform)
                insert_detection(session, run_id, tile_id, conf, polygon)
                commit_counter += 1

            if commit_counter >= COMMIT_INTERVAL:
                session.commit()
                commit_counter = 0

        session.commit()
    session.close()

if __name__ == "__main__":
    main()