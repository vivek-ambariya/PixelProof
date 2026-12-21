-- PixelProof database schema for Neon (Lakebase Postgres).
-- Stores prediction metadata and explanations without storing raw image bytes
-- or base64 heatmaps, keeping rows small and avoiding unnecessary egress.

CREATE TABLE IF NOT EXISTS predictions (
    id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    filename TEXT NOT NULL,
    probability DOUBLE PRECISION NOT NULL,
    verdict TEXT NOT NULL,
    confidence_band TEXT NOT NULL,
    threshold DOUBLE PRECISION NOT NULL,
    calibrated BOOLEAN NOT NULL,
    logit DOUBLE PRECISION NOT NULL,
    image_width INTEGER NOT NULL,
    image_height INTEGER NOT NULL,
    backbone TEXT NOT NULL,
    weights_kind TEXT NOT NULL,
    explanation TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_predictions_created_at
    ON predictions (created_at DESC);
