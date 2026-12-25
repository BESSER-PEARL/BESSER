CREATE TABLE department (dept_name VARCHAR(20), building VARCHAR(15), budget NUMERIC(12,2) CHECK (budget > 0), PRIMARY KEY (dept_name));
CREATE TABLE course (course_id VARCHAR(8), title VARCHAR(50), dept_name VARCHAR(20), credits NUMERIC(2,0) CHECK (credits >= 1),
  PRIMARY KEY (course_id), FOREIGN KEY (dept_name) REFERENCES department (dept_name) ON DELETE SET NULL);
CREATE TABLE prereq (course_id VARCHAR(8), prereq_id VARCHAR(8), PRIMARY KEY (course_id, prereq_id),
  FOREIGN KEY (course_id) REFERENCES course (course_id) ON DELETE CASCADE, FOREIGN KEY (prereq_id) REFERENCES course (course_id));
CREATE TABLE section (course_id VARCHAR(8), sec_id VARCHAR(8), semester VARCHAR(6) CHECK (semester IN ('Fall', 'Winter', 'Spring', 'Summer')),
  year NUMERIC(4,0) CHECK (year > 1701 AND year < 2100), room VARCHAR(7),
  PRIMARY KEY (course_id, sec_id, semester, year), FOREIGN KEY (course_id) REFERENCES course (course_id) ON DELETE CASCADE);
CREATE TABLE student (ID VARCHAR(5), name VARCHAR(20) NOT NULL, tot_cred NUMERIC(3,0) DEFAULT 0 CHECK (tot_cred >= 0), PRIMARY KEY (ID));
CREATE TABLE takes (ID VARCHAR(5), course_id VARCHAR(8), sec_id VARCHAR(8), semester VARCHAR(6), year NUMERIC(4,0), grade VARCHAR(2),
  PRIMARY KEY (ID, course_id, sec_id, semester, year),
  FOREIGN KEY (course_id, sec_id, semester, year) REFERENCES section (course_id, sec_id, semester, year) ON DELETE CASCADE,
  FOREIGN KEY (ID) REFERENCES student (ID) ON DELETE CASCADE);
