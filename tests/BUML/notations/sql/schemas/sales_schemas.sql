CREATE SCHEMA sales;
CREATE SCHEMA archive;
CREATE TABLE sales.customer (customer_no integer NOT NULL, name varchar(80) NOT NULL, CONSTRAINT pk_c PRIMARY KEY (customer_no));
CREATE TABLE sales."Order" (
  id uuid DEFAULT gen_random_uuid() PRIMARY KEY,
  "class" varchar(10),
  "Ship To" text,
  customer_no integer NOT NULL REFERENCES sales.customer,
  replaces uuid REFERENCES sales."Order" (id),
  warehouse_id integer REFERENCES stock.warehouse (id)
);
CREATE TABLE archive."Order" (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  payload jsonb NOT NULL,
  archived_at timestamp NOT NULL
);
CREATE TABLE archive.note (id serial PRIMARY KEY, order_id bigint NOT NULL REFERENCES archive."Order" (id), "text" text);
