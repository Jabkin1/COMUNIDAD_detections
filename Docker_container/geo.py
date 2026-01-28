from shapely.geometry import box

def pixel_bbox_to_geo(bbox, transform):
    x1, y1, x2, y2 = bbox
    lon1, lat1 = transform * (x1, y2)
    lon2, lat2 = transform * (x2, y1)
    return box(lon1, lat1, lon2, lat2)