CREATE OR REPLACE FUNCTION pdx_boot(regclass,integer,integer,bytea) RETURNS text AS '$libdir/vector','pdx_boot' LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;
CREATE OR REPLACE FUNCTION pdx_choose(integer,boolean) RETURNS bigint AS '$libdir/vector','pdx_choose' LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;
CREATE OR REPLACE FUNCTION pdx_stats() RETURNS text AS '$libdir/vector','pdx_stats' LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;
REVOKE ALL ON FUNCTION pdx_boot(regclass,integer,integer,bytea),pdx_choose(integer,boolean),pdx_stats() FROM PUBLIC;
