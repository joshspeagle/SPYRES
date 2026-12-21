// SPDX-License-Identifier: GPL-3.0-or-later
//! Namelist write, read, and live mutation helpers for `&controls` and
//! `&star_job` (`star/private/ctrls_io.f90` and
//! `star/private/star_job_ctrls_io.f90`).

use std::collections::{BTreeMap, HashMap};
use std::fmt::{self, Write as _};
use std::fs;
use std::path::PathBuf;

use serde::ser::{
    self, Serialize, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
};
use spyres_schema::{
    parse_namelist_text, upstream_section_keys, ControlValidationReport,
    ControlValue,
};

use crate::controls::read_controls::ControlsNamelist;
use crate::controls::StarError;
use crate::inlist::parser::{InlistBundle, SectionControls};
use crate::state::model::StarModel;

#[derive(Debug, Clone)]
struct NmlError(String);

impl fmt::Display for NmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NmlError {}

impl ser::Error for NmlError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

#[derive(Debug, Clone)]
enum NmlValue {
    Scalar { nml: String, get: String },
    Seq(Vec<NmlValue>),
}

fn map_nested_key(prefix: &str, field: &str) -> String {
    let low = field.to_ascii_lowercase();
    match prefix {
        "rsp" => match low.as_str() {
            "initial_dump_missing_heaviest"
            | "min_logt_for_opacity_factor_off"
            | "min_logt_for_opacity_factor_on"
            | "max_logt_for_opacity_factor_on"
            | "max_logt_for_opacity_factor_off"
            | "max_timestep_factor"
            | "max_timestep"
            | "force_timestep"
            | "force_timestep_min" => low,
            _ => format!("rsp_{low}"),
        },
        "rsp2" => match low.as_str() {
            "use_tdc_enthalpy_flux_limiter"
            | "change_rsp_flag"
            | "new_rsp_flag"
            | "change_rsp2_flag"
            | "change_rsp2_flag_at_model_number"
            | "new_rsp2_flag"
            | "create_rsp2_model" => low,
            _ => format!("rsp2_{low}"),
        },
        "" => low,
        other => format!("{other}_{low}"),
    }
}

fn escape_fortran_str(s: &str) -> String {
    let doubled = s.replace('\'', "''");
    format!("'{doubled}'")
}

struct NmlStructCollector {
    prefix: String,
    entries: BTreeMap<String, NmlValue>,
}

impl NmlStructCollector {
    fn new(prefix: String) -> Self {
        Self {
            prefix,
            entries: BTreeMap::new(),
        }
    }

    fn insert_field(&mut self, key: &str, val: NmlValue) {
        self.entries.insert(key.to_ascii_lowercase(), val);
    }
}

struct NmlValueSerializer {
    prefix: String,
}

impl NmlValueSerializer {
    fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_owned(),
        }
    }
}

struct NmlStructSer<'a> {
    collector: &'a mut NmlStructCollector,
}

struct NmlNestedStructSer {
    prefix: String,
    collector: NmlStructCollector,
}

struct NmlSeqSer {
    prefix: String,
    items: Vec<NmlValue>,
}

enum NmlCollected {
    One(NmlValue),
    Flattened(BTreeMap<String, NmlValue>),
}

impl<'a> ser::Serializer for &'a mut NmlStructCollector {
    type Ok = ();
    type Error = NmlError;
    type SerializeSeq = ser::Impossible<(), NmlError>;
    type SerializeTuple = ser::Impossible<(), NmlError>;
    type SerializeTupleStruct = ser::Impossible<(), NmlError>;
    type SerializeTupleVariant = ser::Impossible<(), NmlError>;
    type SerializeMap = ser::Impossible<(), NmlError>;
    type SerializeStruct = NmlStructSer<'a>;
    type SerializeStructVariant = ser::Impossible<(), NmlError>;

    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(NmlStructSer { collector: self })
    }

    fn serialize_bool(self, _v: bool) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_i8(self, _v: i8) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_i16(self, _v: i16) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_i32(self, _v: i32) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_i64(self, _v: i64) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_u8(self, _v: u8) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_u16(self, _v: u16) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_u32(self, _v: u32) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_u64(self, _v: u64) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_f32(self, _v: f32) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_f64(self, _v: f64) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_char(self, _v: char) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_str(self, _v: &str) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_some<T: ?Sized + Serialize>(
        self,
        _v: &T,
    ) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_unit(self) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_unit_struct(
        self,
        _name: &'static str,
    ) -> Result<(), Self::Error> {
        Ok(())
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
    ) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_seq(
        self,
        _len: Option<usize>,
    ) -> Result<Self::SerializeSeq, Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_tuple(
        self,
        _len: usize,
    ) -> Result<Self::SerializeTuple, Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_map(
        self,
        _len: Option<usize>,
    ) -> Result<Self::SerializeMap, Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(ser::Error::custom("expected top-level struct"))
    }
}

impl SerializeStruct for NmlStructSer<'_> {
    type Ok = ();
    type Error = NmlError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let nested_prefix = match key {
            "output" | "mix_wind" | "ts_stop" | "colors" => "",
            "rsp" => "rsp",
            "rsp2" => "rsp2",
            _ => self.collector.prefix.as_str(),
        };
        let ser = NmlValueSerializer::new(nested_prefix);
        match value.serialize(ser)? {
            Some(NmlCollected::One(v)) => {
                let mapped = map_nested_key(&self.collector.prefix, key);
                self.collector.insert_field(&mapped, v);
            }
            Some(NmlCollected::Flattened(map)) => {
                for (k, v) in map {
                    self.collector.insert_field(&k, v);
                }
            }
            None => {}
        }
        Ok(())
    }

    fn end(self) -> Result<(), Self::Error> {
        Ok(())
    }
}

impl ser::Serializer for NmlValueSerializer {
    type Ok = Option<NmlCollected>;
    type Error = NmlError;
    type SerializeSeq = NmlSeqSer;
    type SerializeTuple = NmlSeqSer;
    type SerializeTupleStruct = NmlSeqSer;
    type SerializeTupleVariant = NmlSeqSer;
    type SerializeMap = ser::Impossible<Self::Ok, Self::Error>;
    type SerializeStruct = NmlNestedStructSer;
    type SerializeStructVariant = NmlNestedStructSer;

    fn serialize_bool(self, v: bool) -> Result<Self::Ok, Self::Error> {
        let s = if v { ".true." } else { ".false." };
        // `get_star_job` / `get_control` (`star/private/star_job_ctrls_io.f90:
        // 1711-1726`) return the gfortran namelist-written form, which spells
        // logicals `T` / `F`.
        let get = if v { "T" } else { "F" };
        Ok(Some(NmlCollected::One(NmlValue::Scalar {
            nml: String::from(s),
            get: String::from(get),
        })))
    }

    fn serialize_i8(self, v: i8) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(v))
    }
    fn serialize_i16(self, v: i16) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(v))
    }
    fn serialize_i32(self, v: i32) -> Result<Self::Ok, Self::Error> {
        self.serialize_i64(i64::from(v))
    }
    fn serialize_i64(self, v: i64) -> Result<Self::Ok, Self::Error> {
        let s = v.to_string();
        Ok(Some(NmlCollected::One(NmlValue::Scalar {
            nml: s.clone(),
            get: s,
        })))
    }
    fn serialize_u8(self, v: u8) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(v))
    }
    fn serialize_u16(self, v: u16) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(v))
    }
    fn serialize_u32(self, v: u32) -> Result<Self::Ok, Self::Error> {
        self.serialize_u64(u64::from(v))
    }
    fn serialize_u64(self, v: u64) -> Result<Self::Ok, Self::Error> {
        let s = v.to_string();
        Ok(Some(NmlCollected::One(NmlValue::Scalar {
            nml: s.clone(),
            get: s,
        })))
    }
    fn serialize_f32(self, v: f32) -> Result<Self::Ok, Self::Error> {
        self.serialize_f64(f64::from(v))
    }
    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        let s = format!("{v:?}");
        Ok(Some(NmlCollected::One(NmlValue::Scalar {
            nml: s.clone(),
            get: s,
        })))
    }
    fn serialize_char(self, v: char) -> Result<Self::Ok, Self::Error> {
        let s = v.to_string();
        Ok(Some(NmlCollected::One(NmlValue::Scalar {
            nml: escape_fortran_str(&s),
            get: s,
        })))
    }
    fn serialize_str(self, v: &str) -> Result<Self::Ok, Self::Error> {
        Ok(Some(NmlCollected::One(NmlValue::Scalar {
            nml: escape_fortran_str(v),
            get: v.to_owned(),
        })))
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<Self::Ok, Self::Error> {
        Ok(None)
    }
    fn serialize_none(self) -> Result<Self::Ok, Self::Error> {
        Ok(None)
    }
    fn serialize_some<T: ?Sized + Serialize>(
        self,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_unit(self) -> Result<Self::Ok, Self::Error> {
        Ok(None)
    }
    fn serialize_unit_struct(
        self,
        _name: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        Ok(None)
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        variant: &'static str,
    ) -> Result<Self::Ok, Self::Error> {
        self.serialize_str(variant)
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        value: &T,
    ) -> Result<Self::Ok, Self::Error> {
        value.serialize(self)
    }
    fn serialize_seq(
        self,
        _len: Option<usize>,
    ) -> Result<Self::SerializeSeq, Self::Error> {
        Ok(NmlSeqSer {
            prefix: self.prefix,
            items: Vec::new(),
        })
    }
    fn serialize_tuple(
        self,
        _len: usize,
    ) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(NmlSeqSer {
            prefix: self.prefix,
            items: Vec::new(),
        })
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Ok(NmlSeqSer {
            prefix: self.prefix,
            items: Vec::new(),
        })
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Ok(NmlSeqSer {
            prefix: self.prefix,
            items: Vec::new(),
        })
    }
    fn serialize_map(
        self,
        _len: Option<usize>,
    ) -> Result<Self::SerializeMap, Self::Error> {
        Err(ser::Error::custom("unsupported map in namelist"))
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Ok(NmlNestedStructSer {
            prefix: self.prefix.clone(),
            collector: NmlStructCollector::new(self.prefix),
        })
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Ok(NmlNestedStructSer {
            prefix: self.prefix.clone(),
            collector: NmlStructCollector::new(self.prefix),
        })
    }
}

impl SerializeSeq for NmlSeqSer {
    type Ok = Option<NmlCollected>;
    type Error = NmlError;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        let ser = NmlValueSerializer::new(&self.prefix);
        if let Some(NmlCollected::One(v)) = value.serialize(ser)? {
            self.items.push(v);
        }
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(Some(NmlCollected::One(NmlValue::Seq(self.items))))
    }
}

impl SerializeTuple for NmlSeqSer {
    type Ok = Option<NmlCollected>;
    type Error = NmlError;

    fn serialize_element<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleStruct for NmlSeqSer {
    type Ok = Option<NmlCollected>;
    type Error = NmlError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeTupleVariant for NmlSeqSer {
    type Ok = Option<NmlCollected>;
    type Error = NmlError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeSeq::serialize_element(self, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeSeq::end(self)
    }
}

impl SerializeStruct for NmlNestedStructSer {
    type Ok = Option<NmlCollected>;
    type Error = NmlError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        let ser = NmlValueSerializer::new(&self.prefix);
        match value.serialize(ser)? {
            Some(NmlCollected::One(v)) => {
                let mapped = map_nested_key(&self.prefix, key);
                self.collector.insert_field(&mapped, v);
            }
            Some(NmlCollected::Flattened(map)) => {
                for (k, v) in map {
                    self.collector.insert_field(&k, v);
                }
            }
            None => {}
        }
        Ok(())
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(Some(NmlCollected::Flattened(self.collector.entries)))
    }
}

impl SerializeStructVariant for NmlNestedStructSer {
    type Ok = Option<NmlCollected>;
    type Error = NmlError;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<(), Self::Error> {
        SerializeStruct::serialize_field(self, key, value)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        SerializeStruct::end(self)
    }
}

fn flatten_nml_entries(
    entries: &BTreeMap<String, NmlValue>,
) -> BTreeMap<String, (String, String)> {
    let mut out = BTreeMap::new();
    for (k, v) in entries {
        flatten_entry_into(k, v, &mut out);
    }
    out
}

fn flatten_entry_into(
    key: &str,
    val: &NmlValue,
    out: &mut BTreeMap<String, (String, String)>,
) {
    match val {
        NmlValue::Scalar { nml, get } => {
            out.insert(key.to_owned(), (nml.clone(), get.clone()));
        }
        NmlValue::Seq(items) => {
            for (idx, item) in items.iter().enumerate() {
                let sub = format!("{key}({})", idx + 1);
                flatten_entry_into(&sub, item, out);
            }
        }
    }
}

fn format_control_value_pair(val: &ControlValue) -> (String, String) {
    match val {
        ControlValue::Logical(b) => {
            let s = if *b { ".true." } else { ".false." };
            let get = if *b { "T" } else { "F" };
            (String::from(s), String::from(get))
        }
        ControlValue::Integer(i) => {
            let s = i.to_string();
            (s.clone(), s)
        }
        ControlValue::Float(r) => {
            let s = format!("{r:?}");
            (s.clone(), s)
        }
        ControlValue::String(s) => (escape_fortran_str(s), s.clone()),
    }
}

fn collect_struct_map<T: Serialize>(
    value: &T,
    section: Option<&SectionControls>,
) -> Result<BTreeMap<String, (String, String)>, StarError> {
    let mut collector = NmlStructCollector::new(String::new());
    value.serialize(&mut collector).map_err(|e| {
        StarError::InvalidInput(format!("namelist serialize: {e}"))
    })?;
    let mut flat = flatten_nml_entries(&collector.entries);
    if let Some(sec) = section {
        for (k, v) in &sec.scalars {
            flat.entry(k.to_ascii_lowercase())
                .or_insert_with(|| format_control_value_pair(v));
        }
        for (k, list) in &sec.indexed {
            for (sub, v) in list {
                let full_k = format!("{}({sub})", k.to_ascii_lowercase());
                flat.entry(full_k)
                    .or_insert_with(|| format_control_value_pair(v));
            }
        }
    }
    Ok(flat)
}

fn write_namelist_file(
    section_name: &str,
    filename: &str,
    entries: &BTreeMap<String, (String, String)>,
) -> Result<(), StarError> {
    let mut out = format!("&{section_name}\n");
    for (k, (nml, _)) in entries {
        let _ = writeln!(out, "  {} = {nml},", k.to_ascii_uppercase());
    }
    out.push_str("/\n");
    fs::write(filename, out).map_err(|e| {
        StarError::IoError(format!(
            "failed to write {section_name} namelist '{filename}': {e}"
        ))
    })
}

/// Writes `model.job` as a `&star_job` Fortran namelist file to `filename`
/// (`do_write_star_job` in `star/private/star_job_ctrls_io.f90:1667-1690`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] or [`StarError::IoError`] on serialization
/// or file-write failure.
pub fn do_write_star_job(
    model: &StarModel,
    filename: &str,
) -> Result<(), StarError> {
    let trimmed = filename.trim();
    if trimmed.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "do_write_star_job: empty filename \
             (star/private/star_job_ctrls_io.f90:1678)",
        )));
    }
    let map = collect_struct_map(&model.job, None)?;
    write_namelist_file("star_job", trimmed, &map)
}

/// Writes `model.controls` as a `&controls` Fortran namelist file to `fname`
/// (defaulting empty names to `dump_controls.txt`, matching `write_controls` in
/// `star/private/ctrls_io.f90:557-588`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] or [`StarError::IoError`] on serialization
/// or file-write failure.
pub fn write_controls(model: &StarModel, fname: &str) -> Result<(), StarError> {
    let trimmed = fname.trim();
    let filename = if trimmed.is_empty() {
        "dump_controls.txt"
    } else {
        trimmed
    };
    let sec = model.controls_namelist.as_ref().map(|n| &n.section);
    let map = collect_struct_map(&model.controls, sec)?;
    write_namelist_file("controls", filename, &map)
}

fn lookup_namelist_value(
    map: &BTreeMap<String, (String, String)>,
    name: &str,
) -> Option<String> {
    let key = name.trim().to_ascii_lowercase().replace(' ', "");
    map.get(&key).map(|(_, get)| get.clone())
}

/// Returns the formatted value of `&controls` entry `name` from `model`
/// (`get_control` in `star/private/ctrls_io.f90:4206-4248`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `name` is not found in `&controls`.
pub fn get_control(model: &StarModel, name: &str) -> Result<String, StarError> {
    let sec = model.controls_namelist.as_ref().map(|n| &n.section);
    let map = collect_struct_map(&model.controls, sec)?;
    lookup_namelist_value(&map, name).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "get_control: control '{name}' not found \
             (star/private/ctrls_io.f90:4244)"
        ))
    })
}

/// Returns the formatted value of `&star_job` entry `name` from `model`
/// (`get_star_job` in `star/private/star_job_ctrls_io.f90:1693-1736`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `name` is not found in `&star_job`.
pub fn get_star_job(
    model: &StarModel,
    name: &str,
) -> Result<String, StarError> {
    let map = collect_struct_map(&model.job, None)?;
    lookup_namelist_value(&map, name).ok_or_else(|| {
        StarError::InvalidInput(format!(
            "get_star_job: star_job control '{name}' not found \
             (star/private/star_job_ctrls_io.f90:1732)"
        ))
    })
}

fn parse_single_assignment(
    section_name: &str,
    name: &str,
    val: &str,
) -> Result<SectionControls, StarError> {
    let nml = format!("&{section_name} {name} = {val} /\n");
    let blocks = parse_namelist_text(&nml).map_err(|e| {
        StarError::InvalidInput(format!(
            "invalid &{section_name} assignment '{name} = {val}': {e}"
        ))
    })?;
    let mut sec = SectionControls::default();
    for block in &blocks {
        if block.name.eq_ignore_ascii_case(section_name) {
            for assign in &block.assignments {
                sec.insert(assign);
            }
            for (null_name, _, _) in &block.null_assignments {
                sec.insert_null(null_name);
            }
        }
    }
    if sec.all_keys().is_empty() {
        return Err(StarError::InvalidInput(format!(
            "set_{section_name}: failed to parse '{name} = {val}'"
        )));
    }
    if let Some(known) = upstream_section_keys(section_name) {
        for key in sec.all_keys() {
            if !known.contains(key.as_str()) {
                return Err(StarError::InvalidInput(format!(
                    "unknown &{section_name} key '{key}'"
                )));
            }
        }
    }
    Ok(sec)
}

fn make_bundle_from_model(model: &StarModel) -> InlistBundle {
    InlistBundle {
        case_dir: PathBuf::new(),
        entry_inlist: String::new(),
        job: model.job.get().clone(),
        controls: model.controls.get().clone(),
        eos_config: *model.eos_config.get(),
        kap_config: model.kap_config.get().clone(),
        validation_report: ControlValidationReport::default(),
        sections: HashMap::new(),
        allow_unsupported_controls: model
            .controls_namelist
            .as_ref()
            .is_some_and(|n| n.allow_unsupported_controls),
        resolution_factor: None,
    }
}

/// Parses `name = val` as a `&controls` namelist entry and updates
/// `model.controls` (`set_control` in `star/private/ctrls_io.f90:4250-4270`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if parsing fails, the key is unknown, or
/// typed control population rejects the value.
pub fn set_control(
    model: &mut StarModel,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    let sec = parse_single_assignment("controls", name, val)?;
    let mut bundle = make_bundle_from_model(model);
    bundle
        .sections
        .insert(String::from("controls"), sec.clone());
    let allow_unsup = bundle.allow_unsupported_controls;
    bundle
        .validate_star_sections()
        .into_result(allow_unsup)
        .map_err(|e| StarError::InvalidInput(format!("{e} (#1921)")))?;
    bundle.populate_typed_structs_with_options(allow_unsup)?;
    let nml = model
        .controls_namelist
        .get_or_insert_with(|| ControlsNamelist {
            section: SectionControls::default(),
            allow_unsupported_controls: false,
        });
    for assign in sec.namelist_assignments() {
        nml.section.insert(&assign);
    }
    for key in sec.all_keys() {
        if !sec.scalars.contains_key(&key) && !sec.indexed.contains_key(&key) {
            nml.section.insert_null(&key);
        }
    }
    let next_controls = bundle.controls;
    let next_eos = bundle.eos_config;
    let next_kap = bundle.kap_config;
    let _ = model.override_controls_with(
        "star_lib:set_control",
        "star_lib namelist setter",
        |c| *c = next_controls,
    );
    let _ = model.override_eos_config_with(
        "star_lib:set_control",
        "star_lib namelist setter",
        |e| *e = next_eos,
    );
    let _ = model.override_kap_config_with(
        "star_lib:set_control",
        "star_lib namelist setter",
        |k| *k = next_kap,
    );
    Ok(())
}

/// Parses `name = val` as a `&star_job` namelist entry and updates `model.job`
/// (`set_star_job` in `star/private/star_job_ctrls_io.f90:1738-1760`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if parsing fails, the key is unknown, or
/// typed `&star_job` population rejects the value.
pub fn set_star_job(
    model: &mut StarModel,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    let sec = parse_single_assignment("star_job", name, val)?;
    let mut bundle = make_bundle_from_model(model);
    bundle.sections.insert(String::from("star_job"), sec);
    let allow_unsup = bundle.allow_unsupported_controls;
    bundle.populate_typed_structs_with_options(allow_unsup)?;
    let next_job = bundle.job;
    let _ = model.override_job_with(
        "star_lib:set_star_job",
        "star_lib namelist setter",
        |j| *j = next_job,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use spyres_chem::NuclideCatalog;

    #[test]
    fn set_control_without_namelist_defaults_unsupported_to_false() {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let mut model = StarModel::new(
            2,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        );
        assert!(model.controls_namelist.is_none());
        assert!(!make_bundle_from_model(&model).allow_unsupported_controls);
        let err = set_control(&mut model, "not_a_real_control", "1.0")
            .expect_err("expected unsupported-control error without namelist");
        assert_ne!(format!("{err}"), "");
    }

    #[test]
    fn set_control_and_star_set_control_namelist_reject_fill_arrays_with_nans_true(
    ) {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        let mut model = StarModel::new(
            2,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        );
        let err = set_control(&mut model, "fill_arrays_with_NaNs", ".true.")
            .expect_err(
                "set_control must reject fill_arrays_with_NaNs = .true.",
            );
        assert!(
            err.to_string().contains("fill_arrays_with_nans")
                && err.to_string().contains("#1921"),
            "{err}"
        );
        assert!(model.controls_namelist.is_none());

        let err_api = crate::state::star_lib_ext::star_set_control_namelist(
            &mut model,
            "fill_arrays_with_NaNs",
            ".true.",
        )
        .expect_err(
            "star_set_control_namelist must reject fill_arrays_with_NaNs = .true.",
        );
        assert!(
            err_api.to_string().contains("fill_arrays_with_nans")
                && err_api.to_string().contains("#1921"),
            "{err_api}"
        );

        set_control(&mut model, "fill_arrays_with_NaNs", ".false.")
            .expect("fill_arrays_with_NaNs = .false. is accepted");

        if let Some(nml) = model.controls_namelist.as_mut() {
            nml.allow_unsupported_controls = true;
        }
        set_control(&mut model, "fill_arrays_with_NaNs", ".true.")
            .expect("diagnostic allow_unsupported_controls mode allows .true.");
    }
}
