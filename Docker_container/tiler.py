import rasterio
from rasterio.windows import Window

def generate_tiles(dataset, tile_size):
    for row in range(0, dataset.height, tile_size):
        for col in range(0, dataset.width, tile_size):
            yield Window(col, row, tile_size, tile_size), row, col