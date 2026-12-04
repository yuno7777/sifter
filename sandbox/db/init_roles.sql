-- Restricted read-only role used for all model-generated SQL executions.
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sifter_readonly') THEN
        CREATE ROLE sifter_readonly
            LOGIN
            PASSWORD 'sifter_ro_pw'
            NOSUPERUSER
            NOCREATEDB
            NOCREATEROLE
            NOREPLICATION;
    END IF;
END
$$;

ALTER ROLE sifter_readonly SET default_transaction_read_only = on;
ALTER ROLE sifter_readonly SET statement_timeout = '3000ms';
ALTER ROLE sifter_readonly SET work_mem = '16MB';
