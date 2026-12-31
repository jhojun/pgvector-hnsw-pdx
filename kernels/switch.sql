CREATE OR REPLACE FUNCTION sx_boot(regclass,integer,integer,integer) RETURNS integer AS '$libdir/vector','sx_boot' LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;
CREATE OR REPLACE FUNCTION sx_use(integer,integer,integer,boolean) RETURNS bigint AS '$libdir/vector','sx_use' LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;
CREATE OR REPLACE FUNCTION sx_stats() RETURNS text AS '$libdir/vector','sx_stats' LANGUAGE C STRICT VOLATILE PARALLEL UNSAFE;
REVOKE ALL ON FUNCTION sx_boot(regclass,integer,integer,integer),sx_use(integer,integer,integer,boolean),sx_stats() FROM PUBLIC;
