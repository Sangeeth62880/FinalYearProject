CREATE TABLE recipes (
  id INTEGER PRIMARY KEY,
  title TEXT NOT NULL,
  minutes INTEGER
);
CREATE TABLE favourites (user_name TEXT, recipe_id INTEGER);
