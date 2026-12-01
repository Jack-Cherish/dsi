const {sqliteTable,text,integer,primaryKey}=require('drizzle-orm/sqlite-core');
exports.progressMarks=sqliteTable('progress_marks',{
  owner:text('owner').notNull(),
  item:text('item').notNull(),
  checked:integer('checked').notNull(),
  stamp:text('stamp').notNull()
},t=>[primaryKey({columns:[t.owner,t.item]})]);
