import {DatabaseSync} from 'node:sqlite';
import {readFileSync,mkdirSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
const file=process.env.GUIDE_PREVIEW_DB||fileURLToPath(new URL('../.local/preview-data/progress.sqlite',import.meta.url));
mkdirSync(path.dirname(file),{recursive:true});
const sql=new DatabaseSync(file);
sql.exec('CREATE TABLE IF NOT EXISTS preview_migrations(name TEXT PRIMARY KEY)');
const migration='0000_progress_marks.sql';
if(!sql.prepare('SELECT name FROM preview_migrations WHERE name=?').get(migration)){
  sql.exec('BEGIN');
  try{sql.exec(readFileSync(new URL('../drizzle/'+migration,import.meta.url),'utf8'));sql.prepare('INSERT INTO preview_migrations VALUES (?)').run(migration);sql.exec('COMMIT')}
  catch(e){sql.exec('ROLLBACK');throw e}
}
export const previewDB={prepare(text){const stmt=sql.prepare(text);return {bind(...args){return {
  run:()=>stmt.run(...args),all:()=>({results:stmt.all(...args)})
}}}}};
