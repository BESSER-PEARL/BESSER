-- Small demo schema: three tables. A book has one author and one publisher.
CREATE TABLE author (
  id INT NOT NULL AUTO_INCREMENT,
  name VARCHAR(100) NOT NULL,
  email VARCHAR(100),
  PRIMARY KEY (id)
);

CREATE TABLE publisher (
  id INT NOT NULL AUTO_INCREMENT,
  name VARCHAR(100) NOT NULL,
  country VARCHAR(60),
  PRIMARY KEY (id)
);

CREATE TABLE book (
  id INT NOT NULL AUTO_INCREMENT,
  title VARCHAR(150) NOT NULL,
  pages INT,
  author_id INT NOT NULL,
  publisher_id INT NOT NULL,
  PRIMARY KEY (id),
  CONSTRAINT fk_book_author FOREIGN KEY (author_id) REFERENCES author (id),
  CONSTRAINT fk_book_publisher FOREIGN KEY (publisher_id) REFERENCES publisher (id)
);
