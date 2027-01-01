//! Divides a program into sections of features that run the same instructions.
//!
//! The operands of a concatenation can be different expressions, and the bytecode of
//! the whole program has the instructions of all of them. Each feature needs those of
//! one operand. Operands of the same shape share a section, and its batches.
//!
//! A cache computes the entries that a later program reads.

use std::collections::HashMap;
use std::ops::Range;
use std::slice;

use super::bytecode::{ByteCode, Instruction};

/// Features of a program that run the same instructions.
pub(crate) struct Section {
    /// The place of each feature in the output of the program, in ascending order and in the
    /// order of the tables of `bytecode`.
    pub(crate) places: Vec<usize>,
    /// The instructions that these features need. They do not contain a concatenate select.
    pub(crate) bytecode: ByteCode,
}

/// Neighboring features of a program that take the same operand at each concatenation.
pub(crate) struct Stretch<'a> {
    pub(crate) features: &'a [usize],
    /// The places of the features in the output of the program.
    places: Range<usize>,
    /// The instructions of the program that these features need.
    pub(crate) instructions: Vec<usize>,
}

/// Divide the programs of a kernel: the `caches`, each after the caches that it reads, and
/// the `main` program with `num_features` features.
///
/// A cache computes the entries that a later program reads, and its buffer has a place for
/// these alone.
pub(crate) fn divide_kernel(
    caches: &[ByteCode],
    main: &ByteCode,
    num_features: usize,
) -> Vec<Vec<Section>> {
    let programs: Vec<&ByteCode> = caches.iter().chain([main]).collect();
    // The features of each program that something reads.
    let mut read = vec![Vec::new(); programs.len()];
    read[caches.len()].extend(0..num_features);
    let mut divided = Vec::with_capacity(programs.len());
    for (i, bytecode) in programs.iter().enumerate().rev() {
        read[i].sort_unstable();
        read[i].dedup();
        let sections = divide(bytecode, &read[i]);
        for (cache, entries) in sections.iter().flat_map(|s| s.bytecode.cache_reads()) {
            read[cache].extend_from_slice(entries);
        }
        divided.push(sections);
    }
    divided.reverse();
    for section in divided.iter_mut().flatten() {
        section.bytecode.number_cache_entries(&read);
    }
    divided
}

/// Divide the `features` of a program, which are in ascending order, into sections.
fn divide(bytecode: &ByteCode, features: &[usize]) -> Vec<Section> {
    let starts = first_instructions(bytecode);
    let mut sections: Vec<Vec<Stretch>> = Vec::new();
    // The index of the section with these operations.
    let mut section_of: HashMap<String, usize> = HashMap::new();
    let mut place = 0;
    while let Some(&feature) = features.get(place) {
        let path = Path::of(feature, bytecode, &starts);
        let taken = features[place..]
            .iter()
            .take_while(|&&feature| path.is_taken_by(feature, bytecode));
        let places = place..place + taken.count();
        place = places.end;
        let stretch = Stretch {
            features: &features[places.clone()],
            places,
            instructions: path.instructions,
        };
        let operations = bytecode.section(slice::from_ref(&stretch)).operations();
        let section = *section_of.entry(operations).or_insert(sections.len());
        if section == sections.len() {
            sections.push(Vec::new());
        }
        sections[section].push(stretch);
    }
    sections
        .iter()
        .map(|stretches| Section {
            places: stretches.iter().flat_map(|s| s.places.clone()).collect(),
            bytecode: bytecode.section(stretches),
        })
        .collect()
}

/// The way of a feature through a program.
struct Path {
    /// The instructions that the feature needs, in the order of the program.
    instructions: Vec<usize>,
    /// The concatenate selects that these instructions feed, each with whether the feature
    /// takes the left operand.
    sides: Vec<(usize, bool)>,
}

impl Path {
    /// Walk back from the result of the program. At a concatenate select, leave out the
    /// select and the operand that the feature does not take.
    fn of(feature: usize, bytecode: &ByteCode, starts: &[usize]) -> Self {
        let mut instructions = Vec::new();
        let mut sides = Vec::new();
        // The operands to leave out, the next one last.
        let mut discarded = Vec::new();
        let mut end = bytecode.instructions().len();
        while end > 0 {
            if let Some(operand) = discarded.pop_if(|operand: &mut Range<usize>| operand.end == end)
            {
                end = operand.start;
                continue;
            }
            end -= 1;
            if let Instruction::ConcatenateSelect { select_idx } = bytecode.instructions()[end] {
                let select = select_idx as usize;
                let takes_left = bytecode.concat_select_resolved()[select][feature];
                let right = starts[end - 1]..end;
                let left = starts[end]..right.start;
                sides.push((select, takes_left));
                discarded.push(if takes_left { right } else { left });
            } else {
                instructions.push(end);
            }
        }
        instructions.reverse();
        Self {
            instructions,
            sides,
        }
    }

    /// Whether `feature` goes the same way: it takes the same side at each select, and
    /// comes to the same selects for this reason.
    fn is_taken_by(&self, feature: usize, bytecode: &ByteCode) -> bool {
        self.sides.iter().all(|&(select, takes_left)| {
            bytecode.concat_select_resolved()[select][feature] == takes_left
        })
    }
}

/// For each instruction, the first one of those that compute its value. They stand in a row
/// and end with the instruction itself.
fn first_instructions(bytecode: &ByteCode) -> Vec<usize> {
    // The first instruction of each value on the stack.
    let mut stack: Vec<usize> = Vec::new();
    let mut open_scopes = Vec::new();
    let mut starts = Vec::with_capacity(bytecode.instructions().len());
    for (i, instruction) in bytecode.instructions().iter().enumerate() {
        let below = stack
            .len()
            .checked_sub(num_operands(instruction))
            .expect("an instruction comes after its operands");
        let first_operand = stack.drain(below..).next();
        let start = match *instruction {
            Instruction::EnterRowScope { .. } => {
                open_scopes.push(i);
                starts.push(i);
                continue;
            }
            // An edge fill opens its scope in front of its operand.
            Instruction::RowMask { mask_idx }
                if bytecode.row_masks()[mask_idx as usize].is_edge_fill() =>
            {
                open_scopes
                    .pop()
                    .expect("an edge fill opens its scope before it ends")
            }
            _ => first_operand.unwrap_or(i),
        };
        starts.push(start);
        stack.push(start);
    }
    starts
}

/// The number of values that an instruction takes from the stack.
pub(super) fn num_operands(instruction: &Instruction) -> usize {
    match instruction {
        Instruction::LoadValue { .. }
        | Instruction::LoadStaticValue { .. }
        | Instruction::LoadShiftValue { .. }
        | Instruction::LoadCacheValue { .. }
        | Instruction::Const(_)
        | Instruction::EnterRowScope { .. } => 0,

        Instruction::Magnitude
        | Instruction::Angle2
        | Instruction::FlattenSelect { .. }
        | Instruction::ScalarWrapAngle
        | Instruction::FillNonFinite(_)
        | Instruction::ScalarAbs { .. }
        | Instruction::VectorAbs { .. }
        | Instruction::RowMask { .. } => 1,

        Instruction::Displacement
        | Instruction::AngleBetween
        | Instruction::Alignment
        | Instruction::Project
        | Instruction::ProjectScalar
        | Instruction::ProjectComponents
        | Instruction::Reject
        | Instruction::VecAdd
        | Instruction::VecSub
        | Instruction::VecMul
        | Instruction::VecDiv
        | Instruction::ScalarAdd
        | Instruction::ScalarSub
        | Instruction::ScalarMul
        | Instruction::ScalarDiv
        | Instruction::ScalarMin { .. }
        | Instruction::ScalarMax { .. }
        | Instruction::ScaleVecMul
        | Instruction::ScaleVecDiv
        | Instruction::ConcatenateSelect { .. } => 2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{ExprBuilder, concatenate};
    use crate::kernel::{CompileContext, compile_with_caches};
    use crate::logical::LogicalNode;
    use crate::physical::compile_bytecode;
    use crate::primitives::{BroadcastMode, FillMode};
    use crate::types::{Point, Scalar, Temporal, Unshifted, Vector};
    use std::sync::Arc;

    type Expression = ExprBuilder<Scalar, Unshifted, Temporal>;

    /// The distances from the point 0 to the points `to`: two loads, a displacement and a
    /// magnitude.
    fn distances(to: &[usize]) -> Expression {
        let pose = ExprBuilder::<Point>::new("pose", 8);
        pose.select(&[0])
            .expect("select")
            .to(&pose.select(to).expect("select"), true)
            .expect("to")
            .magnitude()
    }

    /// [`distances`] of the row before, with an edge fill. It adds a scope and a mask.
    fn lagged(to: &[usize]) -> Expression {
        distances(to)
            .shift(&[-1], BroadcastMode::ElementWise)
            .expect("shift")
            .finalize_shift(FillMode::Edge)
    }

    fn bytecode_of(graph: &Arc<LogicalNode>) -> ByteCode {
        let context = CompileContext::from_ast(graph);
        let compiled = compile_with_caches(graph, &context).expect("compile").main;
        compile_bytecode(&compiled.op_node, compiled.cardinality).expect("bytecode")
    }

    /// The features and the instructions of each section of an expression.
    fn sections_of(expression: &Expression) -> Vec<(Vec<usize>, String)> {
        let graph = expression.n();
        let features: Vec<usize> = (0..graph.cardinality()).collect();
        divide(&bytecode_of(&graph), &features)
            .into_iter()
            .map(|section| (section.places, shown(&section.bytecode)))
            .collect()
    }

    fn shown(bytecode: &ByteCode) -> String {
        format!("{:?}", bytecode.instructions())
    }

    /// The instructions of `expression` alone, which a section with its features has.
    fn alone(expression: &Expression) -> String {
        shown(&bytecode_of(&expression.n()))
    }

    #[test]
    fn a_program_without_a_concatenation_is_one_section() {
        for expression in [distances(&[1, 2, 3]), lagged(&[1, 2, 3])] {
            assert_eq!(
                sections_of(&expression),
                [(vec![0, 1, 2], alone(&expression))]
            );
        }
    }

    #[test]
    fn each_operand_of_nested_concatenations_is_a_section() {
        let (a, b, c, d) = (
            distances(&[1, 2]),
            distances(&[3]).multiply(2.0).expect("multiply"),
            lagged(&[4, 5, 6]),
            distances(&[7]).add(1.0).expect("add"),
        );
        let left_and_right = concatenate([&concatenate([&a, &b]), &concatenate([&c, &d])]);

        assert_eq!(
            sections_of(&left_and_right),
            [
                (vec![0, 1], alone(&a)),
                (vec![2], alone(&b)),
                (vec![3, 4, 5], alone(&c)),
                (vec![6], alone(&d)),
            ],
        );
    }

    /// An operand of a concatenation starts with the operands of its last instruction, and
    /// two of these are more than one.
    #[test]
    fn an_instruction_with_two_operands_belongs_to_one_section() {
        let pose = ExprBuilder::<Point>::new("pose", 8);
        let step = |to: &[usize]| {
            let from = pose.select(&[0]).expect("select");
            from.to(&pose.select(to).expect("select"), true)
                .expect("to")
        };
        let (left, a, b) = (distances(&[1]), step(&[2]), step(&[3]));
        for right in [
            a.angle(&b, false).expect("angle"),
            a.alignment(&b, false).expect("alignment"),
            a.project_scalar(&b, false).expect("project_scalar"),
            a.project(&b, false).expect("project").magnitude(),
            a.reject(&b, false).expect("reject").magnitude(),
            a.subtract(&b).expect("subtract").magnitude(),
            a.divide(&left).expect("divide").magnitude(),
            left.divide(&a.magnitude()).expect("divide"),
        ] {
            assert_eq!(
                sections_of(&concatenate([&left, &right])),
                [(vec![0], alone(&left)), (vec![1], alone(&right))],
            );
        }
    }

    /// The scope stands in front of the operand of the fill. A section without its scope
    /// or with the one of the other operand reads other rows.
    #[test]
    fn an_edge_fill_keeps_its_scope_on_both_sides() {
        let (now, before) = (distances(&[1, 2]), lagged(&[3]));

        assert_eq!(
            sections_of(&concatenate([&before, &now])),
            [(vec![0], alone(&before)), (vec![1, 2], alone(&now))],
        );
        assert_eq!(
            sections_of(&concatenate([&now, &before])),
            [(vec![0, 1], alone(&now)), (vec![2], alone(&before))],
        );
        assert_eq!(
            sections_of(&concatenate([&before, &lagged(&[4])])),
            [(vec![0, 1], alone(&lagged(&[3, 4])))],
        );
    }

    /// The values of the operands differ only by the points that they read.
    #[test]
    fn operands_of_one_shape_share_a_section() {
        let one_by_one: Vec<Expression> = (0..64).map(|i| distances(&[i % 8])).collect();

        assert_eq!(
            sections_of(&concatenate(&one_by_one)),
            [((0..64).collect(), alone(&distances(&[0])))],
        );
    }

    #[test]
    fn alternating_operands_form_two_sections() {
        let doubled = |to| distances(&[to]).multiply(2.0).expect("multiply");
        let joined = concatenate([
            &distances(&[1]),
            &doubled(2),
            &distances(&[3]),
            &doubled(4),
            &distances(&[5]),
        ]);

        assert_eq!(
            sections_of(&joined),
            [
                (vec![0, 2, 4], alone(&distances(&[0]))),
                (vec![1, 3], alone(&doubled(0))),
            ],
        );
    }

    /// The operands of each pair differ in something that all features of a section share.
    #[test]
    fn what_a_section_shares_keeps_operands_apart() {
        let distance = distances(&[1]);
        let times = |factor| distance.multiply(factor).expect("multiply");
        let without_nan = |value| distance.fill_non_finite(value).expect("fill");
        let before = |fill| {
            distance
                .shift(&[-1], BroadcastMode::ElementWise)
                .expect("shift")
                .finalize_shift(fill)
        };
        let source = |name| ExprBuilder::<Scalar>::new(name, 2);
        let components = ExprBuilder::<Vector>::new("velocity", 1);
        let absolute = |axes: &[usize]| {
            components
                .absolute(Some(axes), Some(1))
                .expect("absolute")
                .flatten()
        };
        let (a, b) = (distance.cache("a"), distances(&[2]).cache("b"));

        for (difference, left, right) in [
            ("sign of a constant", times(0.0), times(-0.0)),
            ("replacement", without_nan(0.0), without_nan(-0.0)),
            (
                "constant fill",
                before(FillMode::Constant(0.0)),
                before(FillMode::Constant(-0.0)),
            ),
            (
                "kind of fill",
                before(FillMode::Edge),
                before(FillMode::Constant(0.0)),
            ),
            ("source", source("x"), source("y")),
            (
                "handling of NaN",
                source("x").reduce_min(true),
                source("x").reduce_min(false),
            ),
            ("component", absolute(&[0]), absolute(&[1])),
            ("cache", a, b),
        ] {
            assert_eq!(
                sections_of(&concatenate([&left, &right])).len(),
                2,
                "{difference}"
            );
        }
    }

    /// Each feature keeps its entries in the tables of its instructions.
    #[test]
    fn a_section_has_the_table_entries_of_its_features() {
        let joined = bytecode_of(&concatenate([&distances(&[5, 6]), &distances(&[3, 1, 2])]).n());
        let sections = divide(&joined, &[0, 1, 2, 3, 4]);

        // The first load of a distance reads the point 0, and the second one its target.
        let [section] = &sections[..] else {
            panic!("{} sections", sections.len());
        };
        assert_eq!(
            section.bytecode.load_resolved(),
            [[(0, 0); 5], [(5, 0), (6, 0), (3, 0), (1, 0), (2, 0)]],
        );
    }
}
