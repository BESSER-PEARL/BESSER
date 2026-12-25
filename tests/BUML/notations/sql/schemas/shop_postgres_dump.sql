--
-- PostgreSQL database dump
--

\restrict 4Jq0b

SET statement_timeout = 0;
SET client_encoding = 'UTF8';
SELECT pg_catalog.set_config('search_path', '', false);

CREATE EXTENSION IF NOT EXISTS "uuid-ossp" WITH SCHEMA public;

CREATE TYPE public.order_status AS ENUM (
    'new',
    'in progress',
    'shipped'
);

ALTER TYPE public.order_status OWNER TO shop;

CREATE FUNCTION public.touch() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
  CREATE TABLE not_a_table (id integer);
  NEW.updated_at = now();
  RETURN NEW;
END;
$$;

CREATE TABLE public.addresses (
    id integer NOT NULL,
    street character varying(120) NOT NULL,
    zip character varying(10),
    country character(2) DEFAULT 'LU'::bpchar NOT NULL
);

CREATE TABLE public.customers (
    id integer NOT NULL,
    email character varying(255) NOT NULL,
    full_name text NOT NULL,
    is_active boolean DEFAULT true NOT NULL,
    billing_address_id integer NOT NULL,
    shipping_address_id integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);

COMMENT ON TABLE public.customers IS 'People who bought something';
COMMENT ON COLUMN public.customers.email IS 'also the login';

CREATE SEQUENCE public.customers_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.customers_id_seq OWNED BY public.customers.id;

CREATE TABLE public.products (
    id bigint NOT NULL,
    sku character varying(32) NOT NULL,
    name text NOT NULL,
    price numeric(10,2) NOT NULL,
    stock integer DEFAULT 0 NOT NULL,
    size character varying(2),
    tags text[],
    CONSTRAINT products_price_check CHECK ((price >= (0)::numeric)),
    CONSTRAINT products_stock_check CHECK (((stock >= 0) AND (stock <= 100000))),
    CONSTRAINT products_size_check CHECK (((size)::text = ANY ((ARRAY['S'::character varying, 'M'::character varying, 'L'::character varying])::text[])))
);

ALTER TABLE public.products ALTER COLUMN id ADD GENERATED ALWAYS AS IDENTITY (
    SEQUENCE NAME public.products_id_seq
    START WITH 1
    INCREMENT BY 1
);

CREATE TABLE public.orders (
    id integer NOT NULL,
    customer_id integer NOT NULL,
    status public.order_status DEFAULT 'in progress'::public.order_status NOT NULL,
    placed_on date NOT NULL
);

CREATE TABLE public.order_items (
    order_id integer NOT NULL,
    product_id bigint NOT NULL,
    quantity integer DEFAULT 1 NOT NULL,
    unit_price numeric(10,2) NOT NULL
);

CREATE VIEW public.open_orders AS
 SELECT orders.id FROM public.orders WHERE (orders.status <> 'shipped'::public.order_status);

ALTER TABLE ONLY public.customers ALTER COLUMN id SET DEFAULT nextval('public.customers_id_seq'::regclass);

COPY public.addresses (id, street, zip, country) FROM stdin;
1	12 rue de l'Alzette	\N	LU
2	It's; a "trap" (	4000	LU
\.

SELECT pg_catalog.setval('public.customers_id_seq', 1, false);

ALTER TABLE ONLY public.addresses
    ADD CONSTRAINT addresses_pkey PRIMARY KEY (id);
ALTER TABLE ONLY public.customers
    ADD CONSTRAINT customers_email_key UNIQUE (email);
ALTER TABLE ONLY public.customers
    ADD CONSTRAINT customers_pkey PRIMARY KEY (id);
ALTER TABLE ONLY public.order_items
    ADD CONSTRAINT order_items_pkey PRIMARY KEY (order_id, product_id);
ALTER TABLE ONLY public.orders
    ADD CONSTRAINT orders_pkey PRIMARY KEY (id);
ALTER TABLE ONLY public.products
    ADD CONSTRAINT products_pkey PRIMARY KEY (id);

CREATE INDEX orders_customer_idx ON public.orders USING btree (customer_id);
CREATE UNIQUE INDEX products_sku_idx ON public.products USING btree (sku);

CREATE TRIGGER touch_customers BEFORE UPDATE ON public.customers FOR EACH ROW EXECUTE FUNCTION public.touch();

ALTER TABLE ONLY public.customers
    ADD CONSTRAINT customers_billing_fkey FOREIGN KEY (billing_address_id) REFERENCES public.addresses(id);
ALTER TABLE ONLY public.customers
    ADD CONSTRAINT customers_shipping_fkey FOREIGN KEY (shipping_address_id) REFERENCES public.addresses(id);
ALTER TABLE ONLY public.order_items
    ADD CONSTRAINT order_items_order_fkey FOREIGN KEY (order_id) REFERENCES public.orders(id) ON DELETE CASCADE;
ALTER TABLE ONLY public.order_items
    ADD CONSTRAINT order_items_product_fkey FOREIGN KEY (product_id) REFERENCES public.products(id);
ALTER TABLE ONLY public.orders
    ADD CONSTRAINT orders_customer_fkey FOREIGN KEY (customer_id) REFERENCES public.customers(id);

GRANT SELECT ON TABLE public.orders TO reporting;
