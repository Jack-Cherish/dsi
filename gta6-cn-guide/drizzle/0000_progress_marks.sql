CREATE TABLE `progress_marks` (
	`owner` text NOT NULL,
	`item` text NOT NULL,
	`checked` integer NOT NULL,
	`stamp` text NOT NULL,
	PRIMARY KEY(`owner`, `item`)
);
