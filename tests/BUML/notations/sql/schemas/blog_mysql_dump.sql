-- MySQL dump 10.13  Distrib 8.0.36, for Linux (x86_64)
/*!40101 SET @OLD_CHARACTER_SET_CLIENT=@@CHARACTER_SET_CLIENT */;
/*!50503 SET NAMES utf8mb4 */;

DROP TABLE IF EXISTS `users`;
/*!40101 SET @saved_cs_client     = @@character_set_client */;
CREATE TABLE `users` (
  `id` int unsigned NOT NULL AUTO_INCREMENT,
  `username` varchar(50) COLLATE utf8mb4_unicode_ci NOT NULL,
  `email` varchar(120) DEFAULT NULL,
  `role` enum('admin','editor','reader') NOT NULL DEFAULT 'reader',
  `active` tinyint(1) NOT NULL DEFAULT '1',
  `last_login` datetime DEFAULT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `username` (`username`),
  UNIQUE KEY `email` (`email`)
) ENGINE=InnoDB AUTO_INCREMENT=3 DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='Everybody who can sign in';

LOCK TABLES `users` WRITE;
INSERT INTO `users` VALUES (1,'ana','ana@example.org','admin',1,NULL),(2,'it''s; me',NULL,'reader',1,NULL);
UNLOCK TABLES;

CREATE TABLE `posts` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `author_id` int unsigned NOT NULL,
  `title` varchar(200) NOT NULL COMMENT 'shown in lists',
  `body` longtext,
  `rating` decimal(3,1) DEFAULT '0.0',
  `published_at` timestamp NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  `flags` set('pinned','hidden') DEFAULT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_author` (`author_id`),
  FULLTEXT KEY `ft` (`title`,`body`),
  CONSTRAINT `fk_posts_users` FOREIGN KEY (`author_id`) REFERENCES `users` (`id`) ON DELETE CASCADE ON UPDATE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

CREATE TABLE `comments` (
  `id` int NOT NULL AUTO_INCREMENT,
  `post_id` bigint NOT NULL,
  `parent_id` int DEFAULT NULL,
  `text` text NOT NULL,
  PRIMARY KEY (`id`),
  CONSTRAINT `c1` FOREIGN KEY (`post_id`) REFERENCES `posts` (`id`),
  CONSTRAINT `c2` FOREIGN KEY (`parent_id`) REFERENCES `comments` (`id`)
) ENGINE=InnoDB;

CREATE TABLE `tags` (
  `name` varchar(30) NOT NULL,
  `group` varchar(30) DEFAULT NULL,
  PRIMARY KEY (`name`)
) ENGINE=InnoDB;

CREATE TABLE `post_tags` (
  `post_id` bigint NOT NULL,
  `tag_name` varchar(30) NOT NULL,
  PRIMARY KEY (`post_id`,`tag_name`),
  KEY `tag_name` (`tag_name`),
  CONSTRAINT `pt1` FOREIGN KEY (`post_id`) REFERENCES `posts` (`id`),
  CONSTRAINT `pt2` FOREIGN KEY (`tag_name`) REFERENCES `tags` (`name`)
) ENGINE=InnoDB;

CREATE TABLE `followers` (
  `follower_id` int unsigned NOT NULL,
  `followed_id` int unsigned NOT NULL,
  UNIQUE KEY `once` (`follower_id`,`followed_id`),
  FOREIGN KEY (`follower_id`) REFERENCES `users` (`id`),
  FOREIGN KEY (`followed_id`) REFERENCES `users` (`id`)
) ENGINE=InnoDB;

DELIMITER ;;
/*!50003 CREATE*/ /*!50017 DEFINER=`root`@`localhost`*/ /*!50003 TRIGGER `t1` BEFORE INSERT ON `posts` FOR EACH ROW BEGIN
  SET NEW.title = TRIM(NEW.title);
END */;;
DELIMITER ;
