#include "experimental/expander.h"

namespace TWIST::Experimental
{
    FuncReplacerVisitor::FuncReplacerVisitor(const tsl::ordered_map<std::string, CustomFuncDef> &defs) : m_definitions(defs)
    {
    }

    vec_basic FuncReplacerVisitor::transformArgs(const vec_basic &args)
    {
        vec_basic new_args;
        new_args.reserve(args.size());
        for (const auto &arg : args) {
            arg->accept(*this);
            new_args.push_back(m_result);
        }
        return new_args;
    }

    void FuncReplacerVisitor::bvisit(const FunctionSymbol &x)
    {
        const std::string &name = x.get_name();

        if (m_definitions.count(name)) {
            const auto &def = m_definitions.at(name);
            const auto &actual_args = x.get_args();

            // Ensure argument counts match
            if (actual_args.size() != def.args.size()) {
                throw std::runtime_error("Argument count mismatch for function: " + name);
            }

            // Update 2: Transform all actual arguments recursively first
            vec_basic transformed_actuals = transformArgs(actual_args);

            // Update 3: Map formal args (a, b) to actual args (10, 20)
            map_basic_basic repl_map;
            for (size_t i = 0; i < def.args.size(); ++i) {
                repl_map[def.args[i]] = transformed_actuals[i];
            }

            // Apply substitution and recursively expand nested custom function calls
            if (m_depth >= max_expansion_depth) {
                throw std::runtime_error("Maximum auxiliary function expansion depth exceeded (possible circular reference in: " + name + ")");
            }
            RCP<const Basic> expanded = def.body->subs(repl_map);
            m_depth++;
            expanded->accept(*this);
            m_depth--;
        }
        else {
            auto new_args = transformArgs(x.get_args());
            m_result = function_symbol(name, new_args);
        }
    }

    // Standard Operators Boilerplate
    void FuncReplacerVisitor::bvisit(const Add &x)
    {
        m_result = add(transformArgs(x.get_args()));
    }

    void FuncReplacerVisitor::bvisit(const Mul &x)
    {
        m_result = mul(transformArgs(x.get_args()));
    }

    void FuncReplacerVisitor::bvisit(const Pow &x)
    {
        x.get_base()->accept(*this);
        auto b = m_result;
        x.get_exp()->accept(*this);
        auto e = m_result;
        m_result = pow(b, e);
    }

    void FuncReplacerVisitor::bvisit(const Abs &x)
    {
        x.get_arg()->accept(*this);
        m_result = abs(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Sin &x)
    {
        x.get_arg()->accept(*this);
        m_result = sin(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Cos &x)
    {
        x.get_arg()->accept(*this);
        m_result = cos(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Tan &x)
    {
        x.get_arg()->accept(*this);
        m_result = tan(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Csc &x)
    {
        x.get_arg()->accept(*this);
        m_result = csc(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Sec &x)
    {
        x.get_arg()->accept(*this);
        m_result = sec(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Cot &x)
    {
        x.get_arg()->accept(*this);
        m_result = cot(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ASin &x)
    {
        x.get_arg()->accept(*this);
        m_result = asin(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ACos &x)
    {
        x.get_arg()->accept(*this);
        m_result = acos(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ATan &x)
    {
        x.get_arg()->accept(*this);
        m_result = atan(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ACsc &x)
    {
        x.get_arg()->accept(*this);
        m_result = acsc(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ASec &x)
    {
        x.get_arg()->accept(*this);
        m_result = asec(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ACot &x)
    {
        x.get_arg()->accept(*this);
        m_result = acot(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Sinh &x)
    {
        x.get_arg()->accept(*this);
        m_result = sinh(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Cosh &x)
    {
        x.get_arg()->accept(*this);
        m_result = cosh(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Tanh &x)
    {
        x.get_arg()->accept(*this);
        m_result = tanh(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Csch &x)
    {
        x.get_arg()->accept(*this);
        m_result = csch(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Sech &x)
    {
        x.get_arg()->accept(*this);
        m_result = sech(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Coth &x)
    {
        x.get_arg()->accept(*this);
        m_result = coth(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ASinh &x)
    {
        x.get_arg()->accept(*this);
        m_result = asinh(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ACosh &x)
    {
        x.get_arg()->accept(*this);
        m_result = acosh(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ATanh &x)
    {
        x.get_arg()->accept(*this);
        m_result = atanh(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ACsch &x)
    {
        x.get_arg()->accept(*this);
        m_result = acsch(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ASech &x)
    {
        x.get_arg()->accept(*this);
        m_result = asech(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ACoth &x)
    {
        x.get_arg()->accept(*this);
        m_result = acoth(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Log &x)
    {
        x.get_arg()->accept(*this);
        m_result = log(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Erf &x)
    {
        x.get_arg()->accept(*this);
        m_result = erf(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Erfc &x)
    {
        x.get_arg()->accept(*this);
        m_result = erfc(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Gamma &x)
    {
        x.get_arg()->accept(*this);
        m_result = gamma(m_result);
    }

    void FuncReplacerVisitor::bvisit(const LogGamma &x)
    {
        x.get_arg()->accept(*this);
        m_result = loggamma(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Floor &x)
    {
        x.get_arg()->accept(*this);
        m_result = floor(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Ceiling &x)
    {
        x.get_arg()->accept(*this);
        m_result = ceiling(m_result);
    }

    void FuncReplacerVisitor::bvisit(const Truncate &x)
    {
        x.get_arg()->accept(*this);
        m_result = truncate(m_result);
    }

    void FuncReplacerVisitor::bvisit(const ATan2 &x)
    {
        x.get_num()->accept(*this);
        auto num = m_result;
        x.get_den()->accept(*this);
        auto den = m_result;
        m_result = atan2(num, den);
    }

    void FuncReplacerVisitor::bvisit(const Max &x)
    {
        m_result = max(transformArgs(x.get_args()));
    }

    void FuncReplacerVisitor::bvisit(const Min &x)
    {
        m_result = min(transformArgs(x.get_args()));
    }

    void FuncReplacerVisitor::bvisit(const Piecewise &x)
    {
        PiecewiseVec new_vec;
        const auto &pvec = x.get_vec();
        new_vec.reserve(pvec.size());
        for (const auto &entry : pvec) {
            entry.first->accept(*this);
            auto expr = m_result;
            new_vec.push_back({ expr, entry.second });
        }
        m_result = piecewise(std::move(new_vec));
    }

    // Catch-all for leaf nodes (integers, symbols, etc.)
    void FuncReplacerVisitor::bvisit(const Basic &x)
    {
        std::ostringstream ss;
        ss << x;
        const auto xname = ss.str();
        if (m_definitions.contains(xname)) {
            const auto &defn = m_definitions.at(xname);
            if (0 == defn.args.size()) {
                if (m_depth >= max_expansion_depth) {
                    throw std::runtime_error("Maximum auxiliary function expansion depth exceeded (possible circular reference in: " + xname + ")");
                }
                m_depth++;
                defn.body->accept(*this);
                m_depth--;
                return;
            }
        }
        m_result = x.rcp_from_this();
    }

    void FunctionExpander::registerFunction(const std::string &name, const std::vector<std::string> &arg_names, const std::string &body_str)
    {

        std::vector<RCP<const Symbol>> arg_syms;
        for (const auto &s : arg_names) {
            arg_syms.push_back(symbol(s));
        }

        m_definitions[name] = { arg_syms, parse(body_str) };
    }

    std::string FunctionExpander::expandString(const std::string &input_str) const
    {
        auto expr = parse(input_str);
        FuncReplacerVisitor visitor(m_definitions);
        expr->accept(visitor);
        return visitor.m_result->__str__();
    }

    auto FunctionExpander::expand(const std::string &input_str) const
    {
        auto expr = parse(input_str);
        FuncReplacerVisitor visitor(m_definitions);
        expr->accept(visitor);
        return visitor.m_result;
    }
} // namespace TWIST::Experimental