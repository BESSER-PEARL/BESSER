-- A library with the constructs MySQL schemas use and a model-driven pipeline may not carry.
-- 8 tables, a many-to-many join table, a self-referencing foreign key, a view, a trigger and a stored procedure.

CREATE TABLE publisher (
  id INT UNSIGNED NOT NULL AUTO_INCREMENT,
  name VARCHAR(120) NOT NULL,
  country CHAR(2) NOT NULL DEFAULT 'US',
  PRIMARY KEY (id),
  UNIQUE KEY uq_publisher_name (name)
) ENGINE=InnoDB;

CREATE TABLE author (
  id INT UNSIGNED NOT NULL AUTO_INCREMENT,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(150) NULL,
  born DATETIME NULL,
  bio TEXT NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uq_author_email (email),
  KEY ix_author_name (name)
) ENGINE=InnoDB;

CREATE TABLE category (
  id INT UNSIGNED NOT NULL AUTO_INCREMENT,
  name VARCHAR(80) NOT NULL,
  parent_id INT UNSIGNED NULL,
  PRIMARY KEY (id),
  CONSTRAINT fk_category_parent FOREIGN KEY (parent_id) REFERENCES category (id) ON DELETE SET NULL
) ENGINE=InnoDB;

CREATE TABLE book (
  id INT UNSIGNED NOT NULL AUTO_INCREMENT,
  title VARCHAR(200) NOT NULL,
  isbn CHAR(13) NOT NULL,
  price DECIMAL(8,2) NOT NULL DEFAULT 0.00,
  pages INT UNSIGNED NULL,
  status ENUM('draft','published','retired') NOT NULL DEFAULT 'draft',
  is_available TINYINT(1) NOT NULL DEFAULT 1,
  cover BLOB NULL,
  published_at DATETIME NULL,
  publisher_id INT UNSIGNED NOT NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uq_book_isbn (isbn),
  KEY ix_book_title (title),
  KEY ix_book_publisher (publisher_id),
  CONSTRAINT ck_book_price CHECK (price >= 0),
  CONSTRAINT fk_book_publisher FOREIGN KEY (publisher_id) REFERENCES publisher (id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE book_author (
  book_id INT UNSIGNED NOT NULL,
  author_id INT UNSIGNED NOT NULL,
  PRIMARY KEY (book_id, author_id),
  CONSTRAINT fk_ba_book FOREIGN KEY (book_id) REFERENCES book (id) ON DELETE CASCADE,
  CONSTRAINT fk_ba_author FOREIGN KEY (author_id) REFERENCES author (id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE book_category (
  book_id INT UNSIGNED NOT NULL,
  category_id INT UNSIGNED NOT NULL,
  position TINYINT NOT NULL DEFAULT 0,
  PRIMARY KEY (book_id, category_id),
  CONSTRAINT fk_bc_book FOREIGN KEY (book_id) REFERENCES book (id) ON DELETE CASCADE,
  CONSTRAINT fk_bc_category FOREIGN KEY (category_id) REFERENCES category (id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE TABLE member (
  id INT UNSIGNED NOT NULL AUTO_INCREMENT,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(150) NOT NULL,
  joined DATETIME NOT NULL,
  PRIMARY KEY (id),
  UNIQUE KEY uq_member_email (email)
) ENGINE=InnoDB;

CREATE TABLE loan (
  id INT UNSIGNED NOT NULL AUTO_INCREMENT,
  book_id INT UNSIGNED NOT NULL,
  member_id INT UNSIGNED NOT NULL,
  loaned_at DATETIME NOT NULL,
  due_at DATETIME NOT NULL,
  returned TINYINT(1) NOT NULL DEFAULT 0,
  PRIMARY KEY (id),
  KEY ix_loan_member (member_id),
  CONSTRAINT ck_loan_dates CHECK (due_at > loaned_at),
  CONSTRAINT fk_loan_book FOREIGN KEY (book_id) REFERENCES book (id) ON DELETE CASCADE,
  CONSTRAINT fk_loan_member FOREIGN KEY (member_id) REFERENCES member (id) ON DELETE CASCADE
) ENGINE=InnoDB;

CREATE VIEW available_books AS
  SELECT id, title, price FROM book WHERE is_available = 1 AND status = 'published';

DELIMITER $$
CREATE TRIGGER trg_loan_marks_book_unavailable AFTER INSERT ON loan
FOR EACH ROW
BEGIN
  UPDATE book SET is_available = 0 WHERE id = NEW.book_id;
END$$

CREATE PROCEDURE sp_return_book(IN loan_id INT UNSIGNED)
BEGIN
  UPDATE loan SET returned = 1 WHERE id = loan_id;
  UPDATE book SET is_available = 1 WHERE id = (SELECT book_id FROM loan WHERE id = loan_id);
END$$
DELIMITER ;
