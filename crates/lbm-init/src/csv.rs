//! Point data from a text table with a header line.
//!
//! The caller names the coordinate columns; every other column becomes a scalar column of
//! the result under the name in the header. Fields are separated by commas, semicolons,
//! tabs or blanks (found from the header unless given); names may be quoted; lines that are
//! empty or start with `#` are skipped.

use std::path::Path;

use rayon::prelude::*;

use crate::error::InitError;
use crate::points::{Column, PointCloud};

/// How a table is read.
#[derive(Clone, Debug, PartialEq)]
pub struct CsvOptions {
    /// Name of the x column.
    pub x: String,
    /// Name of the y column.
    pub y: String,
    /// Name of the z column; `None` for a planar table, whose points get `z = 0`.
    pub z: Option<String>,
    /// Field separator; `None` finds it from the header line.
    pub delimiter: Option<char>,
}

impl Default for CsvOptions {
    fn default() -> Self {
        CsvOptions {
            x: "x".to_string(),
            y: "y".to_string(),
            z: Some("z".to_string()),
            delimiter: None,
        }
    }
}

impl CsvOptions {
    /// The coordinate names of ParaView's "Save Data" for point data: `Points:0` to
    /// `Points:2`.
    pub fn paraview() -> Self {
        CsvOptions {
            x: "Points:0".to_string(),
            y: "Points:1".to_string(),
            z: Some("Points:2".to_string()),
            delimiter: Some(','),
        }
    }
}

fn split<'a>(line: &'a str, delimiter: Option<char>, out: &mut Vec<&'a str>) {
    out.clear();
    match delimiter {
        Some(d) => out.extend(line.split(d).map(str::trim)),
        None => out.extend(line.split_whitespace()),
    }
}

fn unquote(name: &str) -> &str {
    let name = name.trim();
    for quote in ['"', '\''] {
        if name.len() >= 2 && name.starts_with(quote) && name.ends_with(quote) {
            return &name[1..name.len() - 1];
        }
    }
    name
}

/// Reads a table from a file.
pub fn read_csv(path: &Path, options: &CsvOptions) -> Result<PointCloud, InitError> {
    let name = path.display().to_string();
    let bytes = std::fs::read(path).map_err(|source| InitError::Io {
        path: name.clone(),
        source,
    })?;
    let text = std::str::from_utf8(&bytes).map_err(|e| InitError::Format {
        path: name.clone(),
        reason: format!("not UTF-8 text: {e}"),
    })?;
    parse_csv(text, &name, options)
}

/// Reads a table from text; `name` is used in error messages.
pub fn parse_csv(text: &str, name: &str, options: &CsvOptions) -> Result<PointCloud, InitError> {
    let format = |reason: String| InitError::Format {
        path: name.to_string(),
        reason,
    };
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text
        .lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#'));
    let (_, header) = lines
        .next()
        .ok_or_else(|| format("no header line".to_string()))?;
    let delimiter = options
        .delimiter
        .or_else(|| [',', ';', '\t'].into_iter().find(|d| header.contains(*d)));
    let mut fields = Vec::new();
    split(header, delimiter, &mut fields);
    let names: Vec<&str> = fields.iter().map(|f| unquote(f)).collect();
    if let Some((i, n)) = names
        .iter()
        .enumerate()
        .find(|(i, n)| n.is_empty() || names[..*i].contains(n))
    {
        return Err(format(format!(
            "header field {} (`{n}`) is empty or used twice",
            i + 1
        )));
    }
    let find = |column: &str| -> Result<usize, InitError> {
        names
            .iter()
            .position(|n| *n == column)
            .ok_or_else(|| InitError::Column {
                name: column.to_string(),
                reason: format!("not in the header of {name}; it has {}", names.join(", ")),
            })
    };
    let ix = find(&options.x)?;
    let iy = find(&options.y)?;
    let iz = match &options.z {
        Some(z) => Some(find(z)?),
        None => None,
    };
    let width = names.len();

    // Rows are parsed in parallel and kept in file order.
    let rows: Vec<(usize, &str)> = lines.collect();
    let parsed: Result<Vec<Vec<f64>>, InitError> = rows
        .par_iter()
        .map_init(Vec::new, |fields, &(number, line)| {
            split(line, delimiter, fields);
            if fields.len() != width {
                return Err(format(format!(
                    "line {}: {} fields, the header has {width}",
                    number + 1,
                    fields.len()
                )));
            }
            fields
                .iter()
                .enumerate()
                .map(|(c, f)| {
                    unquote(f).parse::<f64>().map_err(|_| {
                        format(format!(
                            "line {}, column `{}`: `{f}` is not a number",
                            number + 1,
                            names[c]
                        ))
                    })
                })
                .collect()
        })
        .collect();
    let parsed = parsed?;

    let mut cloud = PointCloud {
        points: parsed
            .iter()
            .map(|r| [r[ix], r[iy], iz.map_or(0.0, |i| r[i])])
            .collect(),
        columns: Vec::new(),
    };
    for (c, column) in names.iter().enumerate() {
        if c == ix || c == iy || Some(c) == iz {
            continue;
        }
        cloud.columns.push(Column {
            name: column.to_string(),
            components: 1,
            data: parsed.iter().map(|r| r[c]).collect(),
        });
    }
    Ok(cloud)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn commas_quotes_comments_and_planar_tables() {
        let text = "\u{feff}# exported\n\"Points:0\", \"Points:1\",\"Points:2\",p,\"U:0\"\n\
                    0.5,1.5,2.5,101325,3e-1\n\n1,2,3,nan,-4\n";
        let cloud = parse_csv(text, "t.csv", &CsvOptions::paraview()).unwrap();
        assert_eq!(cloud.points, vec![[0.5, 1.5, 2.5], [1.0, 2.0, 3.0]]);
        assert_eq!(cloud.columns.len(), 2);
        assert_eq!(cloud.column("U:0").unwrap().data, vec![0.3, -4.0]);
        assert!(cloud.column("p").unwrap().data[1].is_nan());

        let planar = "x y rho\n0 1 1.2\n2 3 1.3\n";
        let options = CsvOptions {
            z: None,
            ..CsvOptions::default()
        };
        let cloud = parse_csv(planar, "p.txt", &options).unwrap();
        assert_eq!(cloud.points, vec![[0.0, 1.0, 0.0], [2.0, 3.0, 0.0]]);
        assert_eq!(cloud.column("rho").unwrap().data, vec![1.2, 1.3]);

        let semi = "x;y;z;T\n1;2;3;300\n";
        let cloud = parse_csv(semi, "s.csv", &CsvOptions::default()).unwrap();
        assert_eq!(cloud.column("T").unwrap().data, vec![300.0]);
    }

    #[test]
    fn errors_name_the_line_and_the_column() {
        let options = CsvOptions::default();
        let short = parse_csv("x,y,z,p\n1,2,3\n", "a.csv", &options).unwrap_err();
        println!("{short}");
        assert!(short.to_string().contains("line 2"));
        let word = parse_csv("x,y,z,p\n1,2,3,4\n1,2,3,abc\n", "a.csv", &options).unwrap_err();
        println!("{word}");
        assert!(word.to_string().contains("line 3") && word.to_string().contains("`p`"));
        let missing = parse_csv("a,b,c\n1,2,3\n", "a.csv", &options).unwrap_err();
        println!("{missing}");
        assert!(matches!(missing, InitError::Column { .. }));
        assert!(parse_csv("", "a.csv", &options).is_err());
        assert!(parse_csv("x,y,z,x\n", "a.csv", &options).is_err());
    }
}
