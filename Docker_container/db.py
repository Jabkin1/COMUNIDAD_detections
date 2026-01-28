from sqlalchemy import create_engine, Column, Integer, Float, String, UniqueConstraint
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from geoalchemy2 import Geometry
from geoalchemy2.shape import from_shape

Base = declarative_base()

class Detection(Base):
    __tablename__ = "detections"

    id = Column(Integer, primary_key=True)
    run_id = Column(String, nullable=False)
    tile_id = Column(String, nullable=False)
    confidence = Column(Float)
    geom = Column(Geometry("POLYGON", srid=4326))

    __table_args__ = (
        UniqueConstraint("run_id", "tile_id", "geom", name="uq_detection"),
    )

def init_db(db_url):
    engine = create_engine(db_url)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)

def insert_detection(session, run_id, tile_id, confidence, polygon):
    if not polygon.is_valid:
        return
    det = Detection(
        run_id=run_id,
        tile_id=tile_id,
        confidence=confidence,
        geom=from_shape(polygon, srid=4326)
    )
    session.add(det)