-- A MySQL schema with what the mapping has to handle: enum, TINYINT(1), UNSIGNED, DECIMAL, comments,
-- a composite foreign key, a link table, a self reference, a one-to-one key that is the primary key,
-- a check, an index, a view and ON DELETE actions.
CREATE TABLE customer (
    id INT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(50) NOT NULL COMMENT 'full name',
    email VARCHAR(120) UNIQUE,
    vip TINYINT(1) NOT NULL DEFAULT 0,
    status ENUM('active', 'on_hold', 'closed') NOT NULL DEFAULT 'active',
    referred_by INT UNSIGNED NULL,
    CONSTRAINT fk_customer_referrer FOREIGN KEY (referred_by) REFERENCES customer (id) ON DELETE SET NULL
) COMMENT = 'people who buy';

CREATE TABLE `order` (
    id INT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    customer_id INT UNSIGNED NOT NULL,
    total DECIMAL(10, 2) NOT NULL DEFAULT 0.00,
    placed_at DATETIME NULL,
    CONSTRAINT chk_total CHECK (total >= 0),
    CONSTRAINT fk_order_customer FOREIGN KEY (customer_id) REFERENCES customer (id) ON DELETE CASCADE
);

CREATE TABLE profile (
    customer_id INT UNSIGNED NOT NULL PRIMARY KEY,
    bio TEXT,
    CONSTRAINT fk_profile_customer FOREIGN KEY (customer_id) REFERENCES customer (id)
);

CREATE TABLE product (
    sku VARCHAR(20) NOT NULL,
    region CHAR(2) NOT NULL,
    title VARCHAR(100),
    attributes JSON,
    PRIMARY KEY (sku, region),
    INDEX ix_product_title (title)
);

CREATE TABLE order_line (
    order_id INT UNSIGNED NOT NULL,
    sku VARCHAR(20) NOT NULL,
    region CHAR(2) NOT NULL,
    quantity INT NOT NULL DEFAULT 1,
    PRIMARY KEY (order_id, sku, region),
    CONSTRAINT fk_line_order FOREIGN KEY (order_id) REFERENCES `order` (id),
    CONSTRAINT fk_line_product FOREIGN KEY (sku, region) REFERENCES product (sku, region)
);

CREATE TABLE tag (id INT NOT NULL AUTO_INCREMENT PRIMARY KEY, label VARCHAR(30) NOT NULL);

CREATE TABLE customer_tag (
    customer_id INT UNSIGNED NOT NULL,
    tag_id INT NOT NULL,
    PRIMARY KEY (customer_id, tag_id),
    FOREIGN KEY (customer_id) REFERENCES customer (id),
    FOREIGN KEY (tag_id) REFERENCES tag (id)
);

CREATE VIEW vip_customer AS SELECT id, name FROM customer WHERE vip = 1;
