-- Read-only database role for the Research Assistant (run once as a superuser / the table owner).
-- Adjust the database name, schema, table and PASSWORD.  Then set:
--   ASSISTANT_DB_URI=postgresql+psycopg2://assistant_ro:YOUR_PASSWORD@localhost:5432/pipeline
-- The assistant additionally opens every connection with default_transaction_read_only=on, and only runs fixed
-- SELECT templates - but the database role is the real safety net: it cannot write even if the code were wrong.

CREATE ROLE assistant_ro LOGIN PASSWORD 'CHANGE_ME';
ALTER ROLE assistant_ro SET default_transaction_read_only = on;
ALTER ROLE assistant_ro SET statement_timeout = '10s';

REVOKE ALL ON SCHEMA public FROM assistant_ro;
GRANT CONNECT ON DATABASE pipeline TO assistant_ro;
GRANT USAGE ON SCHEMA public TO assistant_ro;

-- ONLY the segment risk table (written by script 11 --postgis-uri). No INSERT / UPDATE / DELETE / DDL.
GRANT SELECT ON TABLE public.final_segment_risk TO assistant_ro;
-- needed only if you want the role to read geometry columns:
-- GRANT SELECT ON TABLE public.spatial_ref_sys TO assistant_ro;
